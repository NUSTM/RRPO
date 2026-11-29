# -*- coding: utf-8 -*-
"""通过 PostgreSQL 缓存 LLM reader 的回答。

缓存未命中时调用 LLM API，将原始回复写入数据库；函数返回值对 base 模型会做后处理。
"""

from openai import OpenAI

import time
import psycopg2
import psycopg2.sql as sql

from typing import List, Optional

from CFG_2 import MetricSetting

from utils_tools import post_process_on_base_model_response


MAX_RETRIES: int = 10
RETRY_DELAY_SECONDS: float = 0.01


def get_reader_response(
        query: str,
        action_passages: list[str],
        case_id: str,
        action_passage_ids: list[str],
        conn: psycopg2.extensions.connection,
        cur: psycopg2.extensions.cursor,
        case_type: str,
        gpu_type: str,
        llm_reader_name: str,
        prompt_template,
        client: OpenAI,
        metric_setting: MetricSetting,
    ) -> Optional[str]:
    """获取 reader 回答：先查数据库缓存，未命中则调用 LLM 并写入缓存。

    包含 API 调用重试。写入缓存的是原始回复；对 base 模型，返回值会再做后处理。
    """
    prompt_class_name = prompt_template.__class__.__name__

    # instruct / chat / Qwen2.5 走 chat API，其余视为 base 模型
    reader_type_flag: bool = any(substring in llm_reader_name.lower() for substring in ("instruct", "chat", "qwen2.5"))

    try:
        search_query = sql.SQL("SELECT response FROM {schema}.{table} WHERE _id = %s AND passage_ids = %s;")
        composed_search_query = search_query.format(
            schema=sql.Identifier(llm_reader_name),
            table=sql.SQL(prompt_class_name)
        )

        # passage_ids 必须与库中数组完全匹配（含顺序）
        cur.execute(composed_search_query, (case_id, action_passage_ids))
        result = cur.fetchone()

        if result:
            response_content = result[0]
            if not reader_type_flag:
                response_content = post_process_on_base_model_response(response_content)
            return response_content

    except psycopg2.Error as db_err:
        print(f"Database query error: {db_err}")

    if reader_type_flag:
        messages = prompt_template.fulfill(action_passages, query)
    else:
        prompt = prompt_template.fulfill(action_passages, query)
    response_content: Optional[str] = None

    for attempt in range(MAX_RETRIES):
        try:
            if reader_type_flag:
                if metric_setting == MetricSetting.ASQA:
                    # ASQA 限制输出长度，规避 vLLM 相关问题
                    max_tokens = 1024
                    if llm_reader_name == "Llama-3.1-8B-Instruct":
                        chat_response = client.chat.completions.create(
                            model=llm_reader_name,
                            messages=messages,
                            temperature=0.3,
                            seed=42,
                            max_tokens=max_tokens,
                        )
                    elif llm_reader_name in {"Qwen2.5-7B", "Qwen2.5-3B"}:
                        chat_response = client.chat.completions.create(
                            model=llm_reader_name,
                            messages=messages,
                            temperature=0.0,
                            seed=42,
                            stop=["\n",],
                            max_tokens=max_tokens,
                        )
                    else:
                        chat_response = client.chat.completions.create(
                            model=llm_reader_name,
                            messages=messages,
                            temperature=0.0,
                            seed=42,
                            max_tokens=max_tokens,
                        )
                else:
                    if llm_reader_name in {"Qwen2.5-7B", "Qwen2.5-3B"}:
                        chat_response = client.chat.completions.create(
                            model=llm_reader_name,
                            messages=messages,
                            temperature=0.0,
                            seed=42,
                            stop=["\n",],
                            frequency_penalty=0.5,
                            presence_penalty=0.3,
                        )
                    else:
                        chat_response = client.chat.completions.create(
                            model=llm_reader_name,
                            messages=messages,
                            temperature=0.0,
                            seed=42,
                        )
                response_content = chat_response.choices[0].message.content
            else:
                completion = client.completions.create(
                    model=llm_reader_name,
                    prompt=prompt,
                    temperature=0.0,
                    seed=42,
                )
                response_content = completion.choices[0].text

            if response_content:
                break

        except Exception as api_err:
            print(f"[function: get_reader_response] LLM API call error on attempt {attempt + 1}: {api_err}")
            if attempt == MAX_RETRIES - 1:
                return None
            time.sleep(RETRY_DELAY_SECONDS)

    if response_content is None:
        print(f"[ERROR] CAN'T get LLM's response after {MAX_RETRIES} retries.")
        print(f'[ERROR] case_id: {case_id}')
        print(f'[ERROR] llm_reader_name: {llm_reader_name}')
        print(f'[ERROR] prompt_class_name: {prompt_class_name}')

    if response_content is not None:
        try:
            insert_query = sql.SQL("""
                INSERT INTO {schema}.{table} (_id, passage_ids, response, case_type, GPU)
                VALUES (%s, %s, %s, %s, %s);
            """)
            composed_insert_query = insert_query.format(
                schema=sql.Identifier(llm_reader_name),
                table=sql.SQL(prompt_class_name)
            )

            cur.execute(composed_insert_query, (
                case_id,
                action_passage_ids,
                response_content,
                case_type,
                gpu_type
            ))
            conn.commit()

        except psycopg2.Error as db_err:
            print(f"Database insert error: {db_err}")
            conn.rollback()
            print("Failed to cache LLM response due to database error. Returning response without caching.")

        if not reader_type_flag:
            response_content = post_process_on_base_model_response(response_content)

        return response_content

    print("[ERROR] Failed to get response from LLM after retries.", flush=True)
    return None


def get_episode_reader_response_with_rank_check(
        query: str,
        action_passages: list[str],
        case_id: str,
        action_passage_ids: list[str],
        conn: psycopg2.extensions.connection,
        cur: psycopg2.extensions.cursor,
        case_type: str,
        gpu_type: str,
        llm_reader_name: str,
        prompt_template,
        clients: list[OpenAI],
        rank: int,
        world_size: int,
        metric_setting: MetricSetting,
    ) -> List[Optional[str]]:
    """获取一个 episode 的 reader 回答，并按 rank 在多个 server 间负载均衡。"""
    server_count = len(clients)
    if world_size % server_count == 0:
        target_client = clients[rank % server_count]
        reranker_per_action_responses = [
            get_reader_response(
                query=query,
                action_passages=action_passages[:(i + 1)],
                case_id=case_id,
                action_passage_ids=action_passage_ids[:(i + 1)],
                conn=conn,
                cur=cur,
                case_type=case_type,
                gpu_type=gpu_type,
                llm_reader_name=llm_reader_name,
                prompt_template=prompt_template,
                client=target_client,
                metric_setting=metric_setting,
                ) for i in range(len(action_passages))
            ]
    else:
        reranker_per_action_responses = []
        for i in range(len(action_passages)):
            reranker_per_action_responses.append(
                get_reader_response(
                    query=query,
                    action_passages=action_passages[:(i + 1)],
                    case_id=case_id,
                    action_passage_ids=action_passage_ids[:(i + 1)],
                    conn=conn,
                    cur=cur,
                    case_type=case_type,
                    gpu_type=gpu_type,
                    llm_reader_name=llm_reader_name,
                    prompt_template=prompt_template,
                    client=clients[i % server_count],
                    metric_setting=metric_setting,
                )
            )

    return reranker_per_action_responses
