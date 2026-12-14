from __future__ import annotations

import asyncio
import inspect
from dataclasses import dataclass
from typing import Any, Awaitable, Callable, Iterable, Mapping, Sequence, TypeVar

from core.message_vocabulary import Vocabulary, scope_messages
from core.providers import TranslationProvider


TBatch = TypeVar("TBatch")
TResult = TypeVar("TResult")
TItem = TypeVar("TItem")
TValue = TypeVar("TValue")


def build_fixed_batches(items: Sequence[TItem], batch_size: int) -> list[list[TItem]]:
    if batch_size <= 0:
        raise ValueError("batch_size must be greater than 0")
    return [list(items[index : index + batch_size]) for index in range(0, len(items), batch_size)]


def build_indexed_batch_map(
    batch: Sequence[TItem],
    item_builder: Callable[[TItem], TValue],
    *,
    key_builder: Callable[[int, TItem], str] | None = None,
) -> dict[str, TValue]:
    build_key = key_builder or (lambda index, _item: str(index))
    return {
        build_key(index, item): item_builder(item)
        for index, item in enumerate(batch)
    }


def find_missing_index_keys(total_items: int, results_by_id: Mapping[str, object]) -> list[int]:
    return [
        index
        for index in range(total_items)
        if str(index) not in results_by_id
    ]


async def _maybe_await(value: TValue | Awaitable[TValue]) -> TValue:
    if inspect.isawaitable(value):
        return await value
    return value


async def run_parallel_batches(
    *,
    batches: Sequence[TBatch],
    parallel_requests: int,
    process_batch: Callable[[int, TBatch], Awaitable[TResult]],
    on_batch_completed: Callable[[int, TBatch, TResult], object | Awaitable[object]],
) -> None:
    if parallel_requests <= 0:
        raise ValueError("parallel_requests must be greater than 0")

    sem = asyncio.Semaphore(parallel_requests)

    async def wrapped_process_batch(batch_index: int, batch: TBatch) -> tuple[int, TBatch, TResult]:
        async with sem:
            result = await process_batch(batch_index, batch)
            return batch_index, batch, result

    tasks = [
        asyncio.create_task(wrapped_process_batch(batch_index, batch))
        for batch_index, batch in enumerate(batches)
    ]

    for finished in asyncio.as_completed(tasks):
        batch_index, batch, result = await finished
        callback_result = on_batch_completed(batch_index, batch, result)
        await _maybe_await(callback_result)


Messages = dict[str, dict[str, Any]]


@dataclass(frozen=True)
class BatchRetry:
    messages: Messages
    label: str = "missing-items"
    reason: str = "missing from response"
    accept: Callable[[int, Any], bool] | None = None


def retry_missing(
    batch: Sequence[TItem],
    messages: Messages,
    results: dict[str, TValue],
    *,
    complete: Callable[[TItem, TValue], bool] | None = None,
) -> Iterable[BatchRetry]:
    """Use the same item-specific completeness check before and after retry."""
    def accept(index: int, value: TValue) -> bool:
        return complete is None or complete(batch[index], value)

    if complete is not None:
        for index in range(len(batch)):
            key = str(index)
            if key in results and not accept(index, results[key]):
                del results[key]
    missing = find_missing_index_keys(len(batch), results)
    if missing:
        yield BatchRetry({str(i): messages[str(i)] for i in missing}, accept=accept)


async def run_model_batches(
    *,
    batches: Sequence[list[TItem]],
    parallel_requests: int,
    provider: TranslationProvider,
    client: Any,
    model: str,
    config: Any,
    max_attempts: int,
    build_message: Callable[[TItem], dict[str, Any]],
    build_contents: Callable[[Messages, bool], Any],
    parse_response: Callable[[Any], TResult],
    on_batch_completed: Callable[[int, list[TItem], TResult], object | Awaitable[object]],
    label: str,
    vocabulary: Vocabulary = None,
    retries: Callable[[Sequence[TItem], Messages, TResult], Iterable[BatchRetry]] | None = None,
    retry_max_attempts: int = 3,
) -> None:
    """Build each batch once. Retry policies see the updated results after each yield."""
    async def process_batch(batch_index: int, batch: list[TItem]) -> TResult:
        batch_label = f"{label} {batch_index + 1}/{len(batches)}"
        messages = scope_messages(build_indexed_batch_map(batch, build_message), vocabulary)

        async def generate(items: Messages, suffix: str = "") -> TResult:
            response = await provider.generate_with_retry(
                client=client,
                model=model,
                contents=build_contents(items, bool(suffix)),
                batch_label=f"{batch_label} {suffix}" if suffix else batch_label,
                max_attempts=retry_max_attempts if suffix else max_attempts,
                config=config,
            )
            return parse_response(response)

        result = await generate(messages)
        if retries is None:
            return result

        if not isinstance(result, dict):
            raise TypeError("Selective retry requires results keyed by message ID")
        for retry in retries(batch, messages, result):
            print(f"  Warning [{batch_label}]: {len(retry.messages)} items {retry.reason}. Retrying them...")
            try:
                extra = await generate(retry.messages, retry.label)
                if not isinstance(extra, dict):
                    raise TypeError("Retry response must be keyed by message ID")
            except Exception as exc:
                print(f"  Retry failed [{batch_label} {retry.label}]: {exc}")
                continue
            # A model can repeat IDs outside the retry subset. Keep earlier decisions.
            for key in retry.messages:
                if key in extra and (retry.accept is None or retry.accept(int(key), extra[key])):
                    result[key] = extra[key]
        return result

    await run_parallel_batches(
        batches=batches,
        parallel_requests=parallel_requests,
        process_batch=process_batch,
        on_batch_completed=on_batch_completed,
    )
