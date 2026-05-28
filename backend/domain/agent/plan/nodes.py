"""Plan-Execute-Replan Agent 的核心节点与提示词模板

plan → execute → replan 三节点，加上最终答案生成。
MAX_TOOL_ROUNDS 控制 execute 节点内工具调用的最大轮数。
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import BaseTool
from loguru import logger

from backend.domain.agent.plan.loop import PlanAgentState

if TYPE_CHECKING:
    from langchain_core.language_models import BaseChatModel

# =========================================================================
# 提示词模板
# =========================================================================

PLAN_SYSTEM_PROMPT = """你是一个任务规划专家。根据用户问题，制定详细的分步执行计划。

要求：
1. 将任务分解为 2-5 个可独立执行的步骤，特殊情况可以为 1 个
2. 每个步骤应该具体、可操作、可验证
3. 步骤之间应有清晰的先后依赖关系
4. 每行一个步骤，以 "- [ ] " 开头，不要添加额外解释

示例输出：
- [ ] 第一步：检索相关文档
- [ ] 第二步：分析文档内容
- [ ] 第三步：生成最终答案"""

EXECUTE_PROMPT = """执行以下任务步骤：

{step}

{previous_results}

要求：
1. 优先使用工具获取所需信息
2. 如果连续搜索 2 次仍未获得满意结果，**不要反复调整关键词重试**，
   直接基于现有信息给出分析结论，明确说明"未能获取到 X 信息"
3. 即使结果不完整，也必须输出结论而非继续搜索"""

REPLAN_SYSTEM_PROMPT = """你是一个任务评估专家。根据已执行步骤的结果，判断剩余计划是否需要调整。

已完成步骤及结果：
{execution_log}

剩余计划：
{remaining_plan}

评估标准：
1. 剩余计划是否还合理？已有结果是否提供了新信息？
2. 如果某步骤因搜索限制或数据缺失无法很好完成，**跳过该步骤**继续执行后续，
   不要新增"换个关键词重试"之类的重复步骤
3. 如果计划完全合理，回复 NO_CHANGE
4. 如果需要调整（跳过/删除/合并/新增步骤），输出更新后的完整剩余计划
   （每行 "- [ ] " 开头，仅剩余步骤）
5. 只有当所有剩余步骤都不可能完成时，才回复 ABORT_PLAN 放弃全盘"""

SUMMARY_PROMPT = """用户问题：{question}

执行计划：{plan}

各步骤执行结果：
{results}

请基于以上执行结果，给出清晰、完整的最终答案。整合所有步骤的发现。"""


# =========================================================================
# 辅助函数
# =========================================================================


def _oneliner(text: str, max_len: int = 100) -> str:
    """将多行文本压缩为单行（换行→空格），超长截断"""
    collapsed = text.replace("\n", " ").replace("\r", " ").strip()
    if len(collapsed) > max_len:
        return collapsed[:max_len] + "…"
    return collapsed


def format_execution_log(results: list[str]) -> str:
    """格式化已执行步骤的结果日志"""
    if not results:
        return "（暂无）"
    lines = []
    for i, r in enumerate(results, 1):
        lines.append(f"步骤 {i} 结果：{r[:800]}")
    return "\n".join(lines)


def format_previous_results(results: list[str]) -> str:
    """格式化前序步骤结果，用于执行提示"""
    if not results:
        return ""
    lines = ["\n之前已完成步骤的结果："]
    for i, r in enumerate(results, 1):
        lines.append(f"- 步骤 {i}: {r[:300]}")
    return "\n".join(lines)


# =========================================================================
# 节点函数
# =========================================================================

MAX_TOOL_ROUNDS = 3


async def _invoke_tool(tool_call: dict, tools: list[BaseTool]) -> str:
    """执行单个工具调用并返回结果字符串"""
    tool_name = tool_call.get("name", "")
    tool_args = tool_call.get("args", {})

    for tool in tools:
        if tool.name == tool_name:
            try:
                result = await tool.ainvoke(tool_args)
                return str(result) if result is not None else ""
            except Exception as e:
                logger.error(f"工具调用失败 | tool={tool_name}, error={e}")
                return f"工具调用失败: {e}"

    logger.warning(f"未找到工具 | tool={tool_name}")
    return f"错误：未找到工具 '{tool_name}'"


async def plan_node(state: PlanAgentState, model: "BaseChatModel") -> dict:
    """计划节点：分析用户问题，生成分步执行计划"""
    logger.info("进入计划节点 | 开始制定执行计划")

    messages = state.get("messages", [])

    last_user_msg = ""
    for msg in reversed(messages):
        if hasattr(msg, "type") and msg.type == "human":
            last_user_msg = msg.content
            break

    if not last_user_msg:
        logger.warning("计划节点 | 未找到用户消息，使用默认任务")
        last_user_msg = "请帮我完成这个任务"

    plan_messages = [
        SystemMessage(content=PLAN_SYSTEM_PROMPT),
        HumanMessage(content=last_user_msg),
    ]

    response = await model.ainvoke(plan_messages)
    plan_text = response.content

    plan = []
    for line in plan_text.split("\n"):
        line = line.strip()
        if line.startswith("- [ ]") or line.startswith("- [x]"):
            step = line[5:].strip()
            if step:
                plan.append(step)

    if not plan:
        plan = [last_user_msg]
        logger.warning("计划节点 | 计划解析失败，使用单步默认计划")

    logger.info(f"计划节点完成 | 共 {len(plan)} 步: {plan}")

    return {
        "plan": plan,
        "current_step": 0,
        "execution_results": [],
        "final_answer": "",
        "step_rounds": [],
        "replan_count": 0,
    }


async def execute_node(state: PlanAgentState, model: "BaseChatModel", tools: list[BaseTool]) -> dict:
    """执行节点：使用工具执行当前步骤，含多轮工具调用循环"""
    plan = state.get("plan", [])
    current = state.get("current_step", 0)

    if current >= len(plan):
        logger.warning("执行节点 | 所有步骤已完成，跳过执行")
        return {}

    step = plan[current]
    logger.info(f"执行节点 | 步骤 [{current + 1}/{len(plan)}]: {step}")

    previous_results = state.get("execution_results", [])
    prompt = EXECUTE_PROMPT.format(
        step=step,
        previous_results=format_previous_results(previous_results),
    )

    model_with_tools = model.bind_tools(tools)
    conversation = [HumanMessage(content=prompt)]
    final_text = ""
    step_rounds: list[dict] = []

    for round_num in range(MAX_TOOL_ROUNDS):
        response = await model_with_tools.ainvoke(conversation)
        conversation.append(response)

        thinking = response.content if response.content else ""

        if response.tool_calls:
            logger.debug(
                f"执行节点 | 第 {round_num + 1} 轮工具调用 | "
                f"tools={[tc['name'] for tc in response.tool_calls]}"
            )
            round_tool_calls = []
            for tc in response.tool_calls:
                tool_result = await _invoke_tool(tc, tools)
                conversation.append(
                    ToolMessage(content=tool_result, tool_call_id=tc["id"])
                )
                round_tool_calls.append({
                    "id": tc["id"],
                    "name": tc["name"],
                    "args": tc["args"],
                    "result": tool_result,
                })
            step_rounds.append({
                "thinking": thinking,
                "tool_calls": round_tool_calls,
            })
        else:
            final_text = thinking
            step_rounds.append({
                "thinking": thinking,
                "tool_calls": [],
            })
            break
    else:
        if conversation:
            last_msg = conversation[-1]
            final_text = last_msg.content if hasattr(last_msg, "content") else ""
            if not step_rounds:
                step_rounds.append({
                    "thinking": final_text,
                    "tool_calls": [],
                })

    result_text = final_text or "步骤执行完成。"
    new_results = list(previous_results) + [result_text]

    logger.info(
        f"执行节点完成 | 步骤 [{current + 1}/{len(plan)}] "
        f"共 {len(step_rounds)} 轮 ReAct | 结果: {_oneliner(result_text, 120)}"
    )

    return {
        "execution_results": new_results,
        "current_step": current + 1,
        "step_rounds": step_rounds,
    }


async def replan_node(state: PlanAgentState, model: "BaseChatModel") -> dict:
    """重规划节点：评估执行结果，决定是否调整计划或生成最终答案"""
    plan = state.get("plan", [])
    current = state.get("current_step", 0)
    results = state.get("execution_results", [])
    replan_count = state.get("replan_count", 0)

    # 所有步骤完成 → 生成最终答案
    if current >= len(plan):
        logger.info("重规划节点 | 所有步骤完成，生成最终答案")
        return await _generate_final_answer(state, model)

    remaining = plan[current:]
    replan_msg = REPLAN_SYSTEM_PROMPT.format(
        execution_log=format_execution_log(results),
        remaining_plan="\n".join(f"- [ ] {s}" for s in remaining),
    )

    logger.info(
        f"重规划节点 | 已完成 {current}/{len(plan)} 步，"
        f"评估剩余 {len(remaining)} 步 | replan_count={replan_count}"
    )

    response = await model.ainvoke([HumanMessage(content=replan_msg)])
    replan_text = response.content.strip()

    # 模型主动放弃
    if "ABORT_PLAN" in replan_text:
        logger.info("重规划节点 | 模型主动放弃剩余计划，生成最终答案")
        return await _generate_final_answer(state, model)

    if "NO_CHANGE" in replan_text:
        logger.info("重规划节点 | 计划无需调整，继续执行")
        remaining_steps = "\n".join(f"  {i + 1}. {s}" for i, s in enumerate(remaining))
        return {"replan_result": f"✅ 计划无需调整，继续执行剩余 {len(remaining)} 步：\n{remaining_steps}"}

    new_steps = []
    for line in replan_text.split("\n"):
        line = line.strip()
        if line.startswith("- [ ]") or line.startswith("- [x]"):
            step = line[5:].strip()
            if step:
                new_steps.append(step)

    if new_steps:
        updated_plan = plan[:current] + new_steps
        logger.info(f"重规划节点 | 计划已调整: {updated_plan}")
        new_plan_lines = "\n".join(f"  {i + 1}. {s}" for i, s in enumerate(new_steps))
        return {
            "plan": updated_plan,
            "replan_result": f"🔄 计划已调整，新的剩余步骤：\n{new_plan_lines}",
            "replan_count": replan_count + 1,
        }

    logger.info("重规划节点 | 无法解析新计划，沿用原计划继续")
    remaining_steps = "\n".join(f"  {i + 1}. {s}" for i, s in enumerate(remaining))
    return {"replan_result": f"⚠️ 无法解析调整计划，沿用原计划继续：\n{remaining_steps}"}


async def _generate_final_answer(state: PlanAgentState, model: "BaseChatModel") -> dict:
    """生成最终答案"""
    messages = state.get("messages", [])
    question = ""
    for msg in reversed(messages):
        if hasattr(msg, "type") and msg.type == "human":
            question = msg.content
            break

    plan_str = "\n".join(
        f"{i + 1}. {s}" for i, s in enumerate(state.get("plan", []))
    )
    results_str = "\n".join(
        f"步骤 {i + 1}：{r[:500]}"
        for i, r in enumerate(state.get("execution_results", []))
    )

    summary_prompt = SUMMARY_PROMPT.format(
        question=question,
        plan=plan_str,
        results=results_str,
    )

    response = await model.ainvoke([HumanMessage(content=summary_prompt)])
    final_answer = response.content
    logger.info(f"重规划节点 | 最终答案已生成，长度：{len(final_answer)}")

    return {"final_answer": final_answer}
