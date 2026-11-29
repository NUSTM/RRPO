# -*- coding: utf-8 -*-
"""不使用数据库缓存，直接调用 LLM reader。带缓存的实现见 using_sql 版本。"""

from CFG_2 import MetricSetting

from openai import OpenAI


def get_reader_response(
        query: str,
        action_passages: list[str],
        llm_reader_name: str,
        prompt_template,
        client,
        metric_setting: MetricSetting,
    ) -> str:
    """调用 LLM reader 生成回答。"""
    messages = prompt_template.fulfill(action_passages, query)

    chat_response = client.chat.completions.create(
        model=llm_reader_name,
        messages=messages,
        temperature=0.0,
        seed=42,
    )
    response = chat_response.choices[0].message.content
    return response


def get_episode_reader_response(
        query: str,
        action_passages: list[str],
        llm_reader_name: str,
        prompt_template,
        client,
        metric_setting: MetricSetting,
    ) -> list[str]:
    """对每个前缀长度调用 reader，返回逐步加入段落时的回答列表。"""
    responses = []
    for i in range(1, len(action_passages) + 1):
        response = get_reader_response(query, action_passages[:i], llm_reader_name, prompt_template, client, metric_setting)
        responses.append(response)

    return responses


def get_episode_reader_response_with_rank_check(
        query: str,
        action_passages: list[str],
        llm_reader_name: str,
        prompt_template,
        clients: list[OpenAI],
        rank: int,
        world_size: int,
        metric_setting: MetricSetting,
    ) -> list[str]:
    """获取一个 episode 的 reader 回答，并按 rank 在多个 server 间负载均衡。"""
    server_count = len(clients)
    if world_size % server_count == 0:
        target_client = clients[rank % server_count]
        reranker_per_action_responses = [
            get_reader_response(query, action_passages[:(i + 1)], llm_reader_name, prompt_template, target_client, metric_setting)
            for i in range(len(action_passages))
        ]
    else:
        reranker_per_action_responses = []
        for i in range(len(action_passages)):
            reranker_per_action_responses.append(
                get_reader_response(
                    query, action_passages[:(i + 1)],
                    llm_reader_name,
                    prompt_template,
                    clients[i % server_count],
                    metric_setting,
                )
            )

    return reranker_per_action_responses
