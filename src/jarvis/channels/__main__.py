"""Run the enabled channels: ``python -m jarvis.channels [--config F] [--once]`` (row 2363).

Starts nothing unless a channel is switched on in config (all default OFF) and
its token variable is set. Answers use read-only tools only. Ctrl-C stops it.
Live run against a real service: UNVERIFIED until a real token exists.
"""

from __future__ import annotations

import argparse
import logging
import sys
import threading

from ..config import ConfigError, JarvisConfig
from .base import ChannelError, ChannelGateway, ChannelPolicy, build_channels, llm_responder

log = logging.getLogger("jarvis.channels")


def channel_plugin_providers() -> tuple[str, ...]:
    """Tool plugin providers for channel mode: the defaults minus MCP.

    MCP tools are never read-only, so a channel could not use them anyway, and
    skipping them avoids spawning every MCP server just to build the registry.
    """
    from ..tools import DEFAULT_PLUGIN_PROVIDERS

    return tuple(p for p in DEFAULT_PLUGIN_PROVIDERS if "mcp_client" not in p)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m jarvis.channels")
    parser.add_argument("--config", default="config/jarvis.yaml")
    parser.add_argument("--once", action="store_true", help="poll each channel once and exit")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    try:
        cfg = JarvisConfig.load(args.config)
        channels = build_channels(cfg.raw)
    except (ConfigError, ChannelError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    if not channels:
        print("No channel is enabled (channels.<name>.enabled: false). Nothing to run.")
        return 0

    from ..memory import build_memory_service
    from ..reminders import ReminderStore
    from ..stages import build_llm
    from ..tools import build_tool_registry

    profile = cfg.llm_profile()
    tools_cfg = cfg.tools_cfg()
    registry = build_tool_registry(
        tools_cfg,
        memory=build_memory_service(cfg.memory_cfg()),
        reminders=ReminderStore(tools_cfg["reminders_db"]),
        app_cfg=cfg.raw,
        plugin_providers=channel_plugin_providers(),
    )
    llm = build_llm(profile)
    gateways = []
    for channel in channels:
        section = (cfg.raw.get("channels") or {}).get(channel.name) or {}
        responder = llm_responder(llm, registry, profile.get("system_prompt", ""), allow_tools=section.get("tools") or [])
        gateways.append(ChannelGateway(channel, responder, ChannelPolicy.from_config(section)))
    if args.once:
        for gw in gateways:
            gw.poll_once()
        return 0
    stop = threading.Event()
    threads = [threading.Thread(target=gw.run, args=(stop,), name=f"channel-{gw.channel.name}", daemon=True) for gw in gateways]
    for t in threads:
        t.start()
    try:
        while any(t.is_alive() for t in threads):
            stop.wait(1.0)
    except KeyboardInterrupt:
        stop.set()
    for t in threads:
        t.join(timeout=5)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
