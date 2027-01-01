"""C-OT-09: with many tools the model gets a core set plus find_tool(query)."""

from jarvis.agent_turn import run_text_turn
from jarvis.stages.base import LlmReply, ToolCall
from jarvis.tool_finder import FIND_TOOL, TurnTools
from jarvis.tools import ToolRegistry, ToolSpec, run_tool_loop


def _spec(name, description="", handler=None, read_only=False):
    return ToolSpec(name, description or name, {"type": "object", "properties": {}},
                    handler or (lambda: f"ran {name}"), read_only=read_only)


def _registry(extra=60, cfg=None):
    reg = ToolRegistry()
    reg.app_cfg = {"tools": {"find_tool": cfg}} if cfg is not None else {}
    reg.register(_spec("add_reminder", "Set a reminder."))
    reg.register(_spec("current_datetime"))
    reg.register(_spec("mcp_jira_create_issue", "Create a Jira issue ticket in a project.",
                       lambda: "needs explicit user confirmation" if not (reg.confirm and reg.confirm("jira", "x"))
                       else "issue created"))
    for i in range(extra):
        reg.register(_spec(f"mcp_other_tool_{i}", f"Unrelated widget number {i}."))
    return reg


def _names(schemas):
    return [s["function"]["name"] for s in schemas]


class ScriptedLlm:
    def __init__(self, *replies):
        self.replies = list(replies)
        self.sent = []
        self.messages = []

    def complete(self, messages, tools=None):
        self.sent.append(_names(tools or []))
        self.messages = list(messages)
        return self.replies.pop(0)


def _call(name, **args):
    return LlmReply(text="", model="m", tool_calls=[ToolCall(id=name, name=name, arguments=args)])


def test_below_the_threshold_nothing_changes():
    reg = _registry(extra=5)
    turn = TurnTools(reg)
    assert turn.schemas() == reg.schemas()
    assert "unknown tool 'find_tool'" in turn.execute(FIND_TOOL, {"query": "jira"})


def test_above_the_threshold_core_plus_find_tool():
    assert sorted(_names(TurnTools(_registry()).schemas())) == ["add_reminder", "current_datetime", FIND_TOOL]


def test_config_threshold_core_and_off_switch():
    assert FIND_TOOL not in _names(TurnTools(_registry(cfg={"enabled": False})).schemas())
    assert FIND_TOOL not in _names(TurnTools(_registry(cfg={"threshold": 100})).schemas())
    named = TurnTools(_registry(extra=3, cfg={"threshold": 2, "core": ["mcp_other_tool_1"]}))
    assert "mcp_other_tool_1" in _names(named.schemas())
    broken = TurnTools(_registry(cfg={"threshold": "lots", "core": "x"}))
    assert FIND_TOOL in _names(broken.schemas())


def test_found_tool_becomes_callable_for_that_turn_only_and_still_confirms():
    reg = _registry()
    llm = ScriptedLlm(_call(FIND_TOOL, query="create a jira ticket"), _call("mcp_jira_create_issue"),
                      LlmReply(text="I need your OK.", model="m"))
    run_tool_loop(llm, reg, [])
    assert "mcp_jira_create_issue" not in llm.sent[0] and "mcp_jira_create_issue" in llm.sent[1]
    assert llm.messages[-1].content == "needs explicit user confirmation"  # same gate, not bypassed
    assert "mcp_jira_create_issue" not in _names(TurnTools(reg).schemas())  # next turn starts clean


def test_a_hidden_tool_is_not_run_before_it_is_found():
    llm = ScriptedLlm(_call("mcp_jira_create_issue"), LlmReply(text="ok", model="m"))
    run_tool_loop(llm, _registry(), [])
    assert FIND_TOOL in llm.messages[-1].content and llm.messages[-1].content.startswith("error")


def test_typed_lane_uses_the_same_selection():
    reg = _registry()
    reg.confirm = lambda action, detail: True
    llm = ScriptedLlm(_call(FIND_TOOL, query="jira issue"), _call("mcp_jira_create_issue"),
                      LlmReply(text="Done.", model="m"))
    assert run_text_turn(llm=llm, registry=reg, user_text="open a ticket") == "Done."
    assert llm.messages[-1].content == "issue created"


def test_only_registered_tools_can_be_discovered():
    """Disabled, blocked and unpinned tools are never registered; a narrowed view cannot reach outside itself."""
    reg = _registry()
    for i in range(70):  # the view must be above the threshold on its own
        reg.register(_spec(f"reader_{i}", "Reads widgets.", read_only=True))
    view = reg.read_only_view()
    turn = TurnTools(view)
    out = turn.execute(FIND_TOOL, {"query": "jira issue ticket"})
    assert "mcp_jira" not in out and "mcp_jira_create_issue" not in _names(turn.schemas())
    assert "no tool matches" in turn.execute(FIND_TOOL, {"query": ""})


def test_search_is_capped_and_goes_through_the_rate_limit():
    class Limit:
        def check(self, name):
            return "slow down" if name == FIND_TOOL else None

    reg = _registry()
    turn = TurnTools(reg)
    turn.execute(FIND_TOOL, {"query": "unrelated widget"})
    assert len(turn.schemas()) <= 3 + 8
    reg.rate_limiter = Limit()
    assert "rate limit" in turn.execute(FIND_TOOL, {"query": "jira"})
