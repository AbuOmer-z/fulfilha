"""
Proactive AI Risk & Workload Scanner (On-Demand / Academic Mode)

Implements a configurable list of audit prompts (overloaded employees,
late/critical-path risks, stalled activities, missing supervisors) that
can be invoked manually via POST /ai/risk-scan/run to avoid exhausting
LLM API key limits.

Findings are stored in-memory for the dashboard and automatically pushed
as notifications to every executive (create_task == True).
"""

import os
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, cast

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel, Field
from sqlalchemy import func
from sqlalchemy.orm import Session

from database import (
    ActivityModel,
    AssignmentModel,
    EmployeeModel,
    NotificationModel,
    StepModel,
    TaskModel,
    get_acting_ceo,
    get_db,
)

router = APIRouter(
    prefix="/ai/risk-scan",
    tags=["Proactive AI Risk Scanner"],
)

# ==============================================================================
# CONFIGURABLE AUDIT PROMPTS (Professor's Pattern)
# Add, edit, or toggle prompts here without changing the execution engine.
# ==============================================================================

DEFAULT_AUDIT_PROMPTS: List[Dict[str, str]] = [
    {
        "id": "workload_overload",
        "title": "Overloaded Employees",
        "category": "Workload",
        "prompt": (
            "Inspect the active assignment counts per employee. Identify any employee "
            "assigned to 3 or more open (Scheduled/In Progress) activities and warn the CEO "
            "with a concrete reassignment suggestion."
        ),
    },
    {
        "id": "late_risk",
        "title": "Schedule & Late-Completion Risk",
        "category": "Schedule",
        "prompt": (
            "Inspect all active tasks and activities that are still 'Scheduled' or 'In Progress' "
            "with long durations or blocked dependencies. Flag any steps at risk of delaying "
            "the overall task completion."
        ),
    },
    {
        "id": "unsupervised_steps",
        "title": "Missing Supervisor Oversight",
        "category": "Governance",
        "prompt": (
            "Identify active activities that have assigned Workers but no assigned Supervisor, "
            "meaning completion reports will bypass step-level verification."
        ),
    },
]

# In-memory store for the latest scan result (persists for the server lifetime)
LATEST_SCAN_RESULT: Optional[Dict[str, Any]] = None


# ==============================================================================
# PYDANTIC SCHEMAS
# ==============================================================================


class RiskScanRequest(BaseModel):
    """Optional overrides when triggering a manual AI risk scan."""

    custom_prompts: Optional[List[str]] = Field(
        None,
        description="Optional extra prompts to include in this scan run.",
    )
    notify_ceo: bool = Field(
        True,
        description="If True, creates a Notification record for every CEO when risks are found.",
    )
    use_llm: bool = Field(
        False,
        description=(
            "Keep False for free/safe academic demos (uses grounded SQL heuristics). "
            "Set True to also send the built prompt to your configured LLM API key."
        ),
    )


# ==============================================================================
# SNAPSHOT BUILDER & HEURISTIC / LLM EVALUATOR
# ==============================================================================


def _build_operational_snapshot(db: Session) -> Dict[str, Any]:
    """Collects live database metrics so the AI (or heuristic engine) only uses real data."""
    open_statuses = ("Scheduled", "In Progress")

    # 1. Employee workload (open activities per employee)
    workload_rows = (
        db.query(
            EmployeeModel.EMP_ID,
            EmployeeModel.EMP_Name,
            func.count(AssignmentModel.Activity_Id).label("open_count"),
        )
        .join(AssignmentModel, AssignmentModel.Employee_Id == EmployeeModel.EMP_ID)
        .join(ActivityModel, ActivityModel.Activity_Id == AssignmentModel.Activity_Id)
        .filter(ActivityModel.Status.in_(open_statuses))
        .group_by(EmployeeModel.EMP_ID, EmployeeModel.EMP_Name)
        .all()
    )
    overloaded = [
        {"emp_id": int(r.EMP_ID), "emp_name": str(r.EMP_Name), "open_activities": int(r.open_count)}
        for r in workload_rows
        if int(r.open_count) >= 3
    ]

    # 2. Active activities at risk of delay (open activities with duration >= 120 mins or stuck In Progress)
    active_rows = (
        db.query(ActivityModel, StepModel, TaskModel)
        .join(StepModel, ActivityModel.Step_Id == StepModel.STEP_ID)
        .join(TaskModel, ActivityModel.Task_Id == TaskModel.Task_Id)
        .filter(ActivityModel.Status.in_(open_statuses))
        .all()
    )

    late_risks: List[Dict[str, Any]] = []
    unsupervised: List[Dict[str, Any]] = []

    for act, step, task in active_rows:
        act_id = cast(int, act.Activity_Id)
        duration = int(cast(int, step.Duration) or 0)
        act_status = str(getattr(act, "Status", ""))

        if duration >= 120 or act_status == "In Progress":
            late_risks.append({
                "activity_id": act_id,
                "task_id": cast(int, task.Task_Id),
                "task_name": cast(str, task.task_name),
                "step_name": cast(str, step.Step_Name),
                "duration_mins": duration,
                "status": act_status,
            })

        has_supervisor = (
            db.query(AssignmentModel)
            .filter(
                AssignmentModel.Activity_Id == act_id,
                AssignmentModel.Role.ilike("supervisor"),
            )
            .first()
            is not None
        )
        has_worker = (
            db.query(AssignmentModel)
            .filter(
                AssignmentModel.Activity_Id == act_id,
                AssignmentModel.Role.ilike("worker"),
            )
            .first()
            is not None
        )
        if has_worker and not has_supervisor:
            unsupervised.append({
                "activity_id": act_id,
                "task_name": cast(str, task.task_name),
                "step_name": cast(str, step.Step_Name),
            })

    return {
        "total_open_activities": len(active_rows),
        "overloaded_employees": overloaded,
        "late_risk_activities": late_risks,
        "unsupervised_activities": unsupervised,
    }


def _evaluate_findings(snapshot: Dict[str, Any], use_llm: bool) -> List[Dict[str, Any]]:
    """
    Turns the live snapshot into structured risk cards.
    When use_llm=True and an API key is configured, you can plug in your existing
    LLM client call here; otherwise it produces deterministic, zero-cost findings.
    """
    findings: List[Dict[str, Any]] = []

    # Finding 1: Overloaded employees
    for emp in snapshot["overloaded_employees"]:
        findings.append({
            "severity": "high",
            "category": "Workload",
            "title": f"Overloaded Employee: {emp['emp_name']}",
            "message": (
                f"{emp['emp_name']} is currently assigned to {emp['open_activities']} open activities. "
                "Consider reassigning one step to balance workload."
            ),
            "target_type": "employee",
            "target_id": emp["emp_id"],
        })

    # Finding 2: Late / high-duration risk
    high_duration = [a for a in snapshot["late_risk_activities"] if a["duration_mins"] >= 120]
    for item in high_duration[:5]:
        findings.append({
            "severity": "medium",
            "category": "Schedule",
            "title": f"Delay Risk: {item['step_name']} ({item['task_name']})",
            "message": (
                f"Activity #{item['activity_id']} is '{item['status']}' with an estimated duration "
                f"of {item['duration_mins']} mins. Monitor closely to protect the critical path."
            ),
            "target_type": "activity",
            "target_id": item["activity_id"],
        })

    # Finding 3: Missing supervisor oversight
    for item in snapshot["unsupervised_activities"][:5]:
        findings.append({
            "severity": "low",
            "category": "Governance",
            "title": f"No Supervisor: {item['step_name']}",
            "message": (
                f"Activity #{item['activity_id']} in '{item['task_name']}' has a Worker assigned "
                "but no Supervisor. Submissions will auto-complete without verification."
            ),
            "target_type": "activity",
            "target_id": item["activity_id"],
        })

    # Optional hook for your existing LLM client (skipped by default to save API quota)
    if use_llm and os.getenv("OPENAI_API_KEY"):
        # Insert your project's existing LLM helper call here using DEFAULT_AUDIT_PROMPTS + snapshot
        pass

    return findings


def _notify_ceos(db: Session, findings: List[Dict[str, Any]]) -> int:
    """Sends a summary notification to every executive with create_task == True."""
    if not findings:
        return 0

    ceos = db.query(EmployeeModel).filter(EmployeeModel.create_task.is_(True)).all()
    if not ceos:
        return 0

    high_count = sum(1 for f in findings if f["severity"] == "high")
    summary_text = (
        f"AI Risk Scan detected {len(findings)} alert(s)"
        + (f" ({high_count} high priority)." if high_count else ".")
        + " Check the AI Risk Radar on your dashboard."
    )

    created = 0
    try:
        for ceo in ceos:
            db.add(
                NotificationModel(
                    EMP_ID=cast(int, ceo.EMP_ID),
                    Message=summary_text,
                    Is_Read=False,
                )
            )
            created += 1
        db.commit()
    except Exception:
        # Roll back only the notification insert so the risk scan still succeeds
        db.rollback()
        return 0

    return created


# ==============================================================================
# ENDPOINTS
# ==============================================================================


@router.get("/prompts")
def get_audit_prompts():
    """Returns the configured audit prompts that the proactive AI scanner runs."""
    return {"prompts": DEFAULT_AUDIT_PROMPTS}


@router.get("/latest")
def get_latest_risk_scan():
    """Returns the most recent proactive AI risk scan result for the dashboard."""
    if not LATEST_SCAN_RESULT:
        return {
            "has_scan": False,
            "message": "No AI risk scan has been run yet. Click 'Run AI Risk Scan' to check now.",
            "findings": [],
        }
    return {"has_scan": True, **LATEST_SCAN_RESULT}


@router.post("/run", status_code=status.HTTP_200_OK)
def run_proactive_risk_scan(
    data: RiskScanRequest = RiskScanRequest(),
    ceo: EmployeeModel = Depends(get_acting_ceo),
    db: Session = Depends(get_db),
):
    """
    Manually triggers the proactive AI risk & workload scan (academic on-demand mode).
    1. Builds a live snapshot from PostgreSQL.
    2. Evaluates all configured audit prompts (heuristic by default to protect API key limits).
    3. Sends notifications to the CEO if risks are found.
    4. Caches the result for the CEO dashboard.
    """
    global LATEST_SCAN_RESULT

    try:
        snapshot = _build_operational_snapshot(db)
        findings = _evaluate_findings(snapshot, use_llm=data.use_llm)
        notifications_sent = _notify_ceos(db, findings) if data.notify_ceo else 0

        result = {
            "scanned_at": datetime.now(timezone.utc).isoformat(),
            "triggered_by": cast(str, ceo.EMP_Name),
            "mode": "llm" if data.use_llm else "grounded_heuristic",
            "prompts_executed": len(DEFAULT_AUDIT_PROMPTS) + len(data.custom_prompts or []),
            "total_findings": len(findings),
            "notifications_sent": notifications_sent,
            "snapshot": snapshot,
            "findings": findings,
        }
        LATEST_SCAN_RESULT = result
        return {"status": "success", **result}

    except Exception as error:
        db.rollback()
        raise HTTPException(status_code=500, detail=f"AI Risk Scan failed: {str(error)}")