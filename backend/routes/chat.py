"""
routes/chat.py — Conversation CRUD REST endpoints and WebSocket streaming chat.
"""

import asyncio
import json
import time
from contextlib import aclosing
from typing import Optional

from fastapi import APIRouter, HTTPException, WebSocket, WebSocketDisconnect
from pydantic import BaseModel

from backend.chat_database import (
    add_message,
    create_conversation,
    delete_conversation,
    get_conversation,
    get_messages,
    list_conversations,
    search_conversations,
    update_conversation_settings,
    update_conversation_title,
)
from backend.config import (
    DEFAULT_TEMPERATURE,
    SYSTEM_PROMPT,
    WS_FLUSH_INTERVAL_MS,
    logger,
)
from backend.context import prepare_chat_context

router = APIRouter(tags=["chat"])


# ── REST: Conversation Management ──────────────────────────────────


class CreateConversationRequest(BaseModel):
    title: str = "New Chat"


class RenameConversationRequest(BaseModel):
    title: str


def _format_title(text: str) -> str:
    cleaned = " ".join((text or "").split())
    if not cleaned:
        return "New Chat"
    return cleaned[:60] + ("..." if len(cleaned) > 60 else "")


@router.get("/api/chat/conversations")
async def api_list_conversations(q: Optional[str] = None):
    """List conversations (or filter by search query)."""
    if q and q.strip():
        return await search_conversations(q.strip())
    return await list_conversations()


@router.post("/api/chat/conversations")
async def api_create_conversation(req: CreateConversationRequest):
    """Create a new conversation."""
    title = (req.title or "").strip() or "New Chat"
    return await create_conversation(title)


@router.get("/api/chat/conversations/{conv_id}")
async def api_get_conversation(conv_id: str):
    """Get a conversation and its messages."""
    conv = await get_conversation(conv_id)
    if not conv:
        raise HTTPException(status_code=404, detail="Conversation not found.")
    messages = await get_messages(conv_id)
    return {"conversation": conv, "messages": messages}


@router.put("/api/chat/conversations/{conv_id}")
async def api_rename_conversation(conv_id: str, req: RenameConversationRequest):
    """Rename a conversation."""
    title = (req.title or "").strip()
    if not title:
        raise HTTPException(status_code=400, detail="Conversation title cannot be empty.")
    updated = await update_conversation_title(conv_id, title)
    if not updated:
        raise HTTPException(status_code=404, detail="Conversation not found.")
    return {"status": "ok"}


@router.delete("/api/chat/conversations/{conv_id}")
async def api_delete_conversation(conv_id: str):
    """Delete a conversation."""
    deleted = await delete_conversation(conv_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Conversation not found.")
    return {"status": "ok"}


# ── WebSocket: Streaming Chat ──────────────────────────────────────


@router.websocket("/ws/chat")
async def websocket_chat(websocket: WebSocket):
    """WebSocket endpoint for streaming chat with micro-batching and live cancel."""
    from backend.model_manager import model_manager

    await websocket.accept()
    pending_messages: asyncio.Queue[dict | None] = asyncio.Queue()

    try:
        while True:
            data = None
            if not pending_messages.empty():
                try:
                    data = pending_messages.get_nowait()
                except asyncio.QueueEmpty:
                    pass

            if data is None:
                raw = await websocket.receive_text()
                try:
                    data = json.loads(raw)
                except (json.JSONDecodeError, TypeError):
                    await websocket.send_json({"type": "error", "message": "Invalid JSON message."})
                    continue

            if not isinstance(data, dict):
                await websocket.send_json({"type": "error", "message": "Invalid request payload."})
                continue

            if data.get("type") == "cancel":
                model_manager.cancel_generation()
                await websocket.send_json({"type": "cancelled"})
                continue

            conv_id = data.get("conversation_id")
            raw_message = data.get("message")
            user_message = raw_message.strip() if isinstance(raw_message, str) else ""

            raw_temp = data.get("temperature", DEFAULT_TEMPERATURE)
            try:
                temperature = float(DEFAULT_TEMPERATURE if raw_temp is None else raw_temp)
            except (TypeError, ValueError):
                temperature = DEFAULT_TEMPERATURE
            if temperature != temperature:  # NaN guard
                temperature = DEFAULT_TEMPERATURE
            else:
                temperature = max(0.0, min(2.0, temperature))

            if not user_message:
                await websocket.send_json({"type": "error", "message": "Empty message."})
                continue

            if not model_manager.is_loaded:
                await websocket.send_json({
                    "type": "error",
                    "message": "No model loaded. Load a model first from Chat settings.",
                })
                continue

            status = model_manager.get_status()
            active_model_path = status.get("path", "")

            if not conv_id:
                conv = await create_conversation(
                    _format_title(user_message),
                    model_path=active_model_path,
                    temperature=temperature,
                )
                conv_id = conv["id"]
                should_auto_title = False
                await websocket.send_json({"type": "conversation_created", "conversation": conv})
            else:
                existing = await get_conversation(conv_id)
                if not existing:
                    await websocket.send_json({"type": "error", "message": "Conversation not found."})
                    continue
                should_auto_title = existing.get("title") == "New Chat"
                await update_conversation_settings(
                    conv_id, model_path=active_model_path, temperature=temperature
                )

            try:
                await add_message(conv_id, "user", user_message)
            except Exception as exc:
                await websocket.send_json({"type": "error", "message": f"Failed to save message: {exc}"})
                continue

            db_messages = await get_messages(conv_id)
            chat_messages = [{"role": m["role"], "content": m["content"]} for m in db_messages]
            if not chat_messages or chat_messages[0].get("role") != "system":
                chat_messages.insert(0, {"role": "system", "content": SYSTEM_PROMPT})

            n_ctx = model_manager.context_size
            tokenize_fn = getattr(model_manager, "count_tokens", None)
            chat_messages, max_tokens = await asyncio.to_thread(
                prepare_chat_context, chat_messages, n_ctx, tokenize_fn
            )

            cancel_event = asyncio.Event()

            async def _listen_for_cancel():
                try:
                    while not cancel_event.is_set():
                        try:
                            raw_msg = await asyncio.wait_for(websocket.receive_text(), timeout=0.5)
                        except asyncio.TimeoutError:
                            continue
                        try:
                            msg = json.loads(raw_msg)
                        except (json.JSONDecodeError, TypeError):
                            continue
                        if not isinstance(msg, dict):
                            continue
                        if msg.get("type") == "cancel":
                            model_manager.cancel_generation()
                            cancel_event.set()
                        else:
                            await pending_messages.put(msg)
                except WebSocketDisconnect:
                    model_manager.cancel_generation()
                    cancel_event.set()
                except Exception:
                    model_manager.cancel_generation()
                    cancel_event.set()

            listener_task = asyncio.create_task(_listen_for_cancel())
            stream_start_time = time.monotonic()

            async def _send_heartbeat():
                while not cancel_event.is_set():
                    await asyncio.sleep(5)
                    if cancel_event.is_set():
                        break
                    try:
                        await websocket.send_json({
                            "type": "heartbeat",
                            "elapsed": round(time.monotonic() - stream_start_time, 1),
                        })
                    except Exception:
                        break

            heartbeat_task = asyncio.create_task(_send_heartbeat())

            full_response = ""
            generation_cancelled = False
            token_buffer = ""
            last_flush = 0.0
            first_token_time: Optional[float] = None
            cancel_wait_task = asyncio.create_task(cancel_event.wait())

            try:
                async with aclosing(
                    model_manager.agenerate_stream(
                        messages=chat_messages,
                        max_tokens=max_tokens,
                        temperature=temperature,
                    )
                ) as token_stream:
                    while True:
                        if cancel_event.is_set():
                            generation_cancelled = True
                            break

                        next_task = asyncio.create_task(token_stream.__anext__())
                        done, _ = await asyncio.wait(
                            {next_task, cancel_wait_task},
                            return_when=asyncio.FIRST_COMPLETED,
                        )

                        if cancel_wait_task in done and next_task not in done:
                            next_task.cancel()
                            try:
                                await next_task
                            except (asyncio.CancelledError, StopAsyncIteration, Exception):
                                pass
                            generation_cancelled = True
                            break

                        try:
                            token_chunk = next_task.result()
                        except StopAsyncIteration:
                            break

                        if cancel_event.is_set():
                            generation_cancelled = True
                            break

                        if token_chunk == model_manager.THINKING_SENTINEL:
                            try:
                                await websocket.send_json({"type": "status", "message": "Thinking..."})
                            except Exception:
                                pass
                            continue

                        if first_token_time is None:
                            first_token_time = time.monotonic()

                        full_response += token_chunk
                        token_buffer += token_chunk

                        now = time.monotonic()
                        if (now - last_flush) * 1000 >= WS_FLUSH_INTERVAL_MS:
                            try:
                                await websocket.send_json({"type": "token", "content": token_buffer})
                                token_buffer = ""
                                last_flush = now
                            except Exception:
                                model_manager.cancel_generation()
                                generation_cancelled = True
                                break

                if token_buffer and not generation_cancelled:
                    try:
                        await websocket.send_json({"type": "token", "content": token_buffer})
                    except Exception:
                        model_manager.cancel_generation()
                        generation_cancelled = True

                if full_response:
                    await add_message(conv_id, "assistant", full_response)

                if should_auto_title and len(db_messages) <= 1:
                    await update_conversation_title(conv_id, _format_title(user_message))

                if generation_cancelled:
                    try:
                        await websocket.send_json({
                            "type": "cancelled",
                            "conversation_id": conv_id,
                            "full_content": full_response,
                        })
                    except Exception:
                        pass
                else:
                    metrics = {}
                    last_stats = getattr(model_manager, "last_generation_stats", None)
                    if callable(last_stats):
                        metrics = last_stats() or {}
                    elif first_token_time is not None:
                        ttft_ms = round((first_token_time - stream_start_time) * 1000)
                        metrics = {"ttft_ms": ttft_ms}

                    await websocket.send_json({
                        "type": "done",
                        "conversation_id": conv_id,
                        "full_content": full_response,
                        "metrics": metrics,
                    })

            except Exception as exc:
                logger.exception("Inference error in WebSocket chat")
                model_manager.cancel_generation()
                if full_response:
                    try:
                        await add_message(conv_id, "assistant", full_response)
                    except Exception:
                        pass
                try:
                    await websocket.send_json({"type": "error", "message": f"Inference error: {exc}"})
                except Exception:
                    pass
            finally:
                cancel_event.set()
                cancel_wait_task.cancel()
                listener_task.cancel()
                heartbeat_task.cancel()
                for task in (cancel_wait_task, listener_task, heartbeat_task):
                    try:
                        await task
                    except (asyncio.CancelledError, Exception):
                        pass

    except WebSocketDisconnect:
        model_manager.cancel_generation()
        while not pending_messages.empty():
            try:
                pending_messages.get_nowait()
            except asyncio.QueueEmpty:
                break
    except Exception as exc:
        logger.exception("WebSocket chat connection error")
        model_manager.cancel_generation()
        try:
            await websocket.send_json({"type": "error", "message": f"Connection error: {exc}"})
        except Exception:
            pass
