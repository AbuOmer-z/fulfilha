"""Submit employee reports, enforce assignment & dependency rules, and verify activities."""

from datetime import datetime, timezone
from typing import Optional, cast

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from audit_log import log_audit_event
from database import (
    ActivityModel,
    AssignmentModel,
    EmployeeModel,
    ReportModel,
    StepDependencyModel,
    StepModel,
    TaskModel,
    get_acting_ceo,
    get_db,
)
from notifications import create_report_notifications

router = APIRouter(
    prefix="/reports",
    tags=["Field Reporting & Step Verification"],
)


# ==============================================================================
# PYDANTIC SCHEMAS (DTOs)
# ==============================================================================


class ReportCreateRequest(BaseModel):
    """Fields for an employee report submitted against a task activity."""

    emp_id: int = Field(..., description="EMP_ID of the employee writing the report")
    activity_id: int = Field(..., description="Unique Activity_Id of the target Activity")
    report_type: str = Field(..., description="e.g., 'Completion Sign-Off', 'suggestion', 'Issue / Blocker'")
    report_content: str = Field(..., description="Detailed text narrative of the report")
    is_assignment_submission: bool = Field(
        False,
        description="True if this is an official step completion submission; False for general logs/suggestions.",
    )


class StepVerifyRequest(BaseModel):
    """Supervisor review decision and optional feedback for an activity."""

    supervisor_id: int = Field(..., description="EMP_ID of the assigned Activity Supervisor reviewing the step")
    activity_id: int = Field(..., description="Unique Activity_Id being verified")
    approved: bool = Field(..., description="True to mark activity Completed; False to keep In Progress")
    review_note: Optional[str] = Field(None, description="Optional feedback logged by the supervisor")


class CeoSignOffRequest(BaseModel):
    """Completed activity identifiers submitted for final CEO sign-off."""

    activity_ids: list[int] = Field(..., min_length=1, description="List of Completed Activity_Ids to mark as Done")


# ==============================================================================
# ENDPOINTS
# ==============================================================================


@router.post("/submit", status_code=status.HTTP_201_CREATED)
def submit_report(data: ReportCreateRequest, db: Session = Depends(get_db)):
    """
    Save an employee report anchored to an Activity_Id.
    - Rule 1 (ALL report types): Employee must be assigned to this exact Activity_Id in Assignment.
    - Rule 2 (Official submissions): All prerequisite steps in Step_Dependency for this Task must be Completed/Done.
    - Rule 3: If a Supervisor is assigned to the Activity, keep it 'In Progress' awaiting approval;
              otherwise mark it 'Completed' with End timestamp.
    """
    employee = db.query(EmployeeModel).filter(EmployeeModel.EMP_ID == data.emp_id).first()
    if not employee:
        raise HTTPException(status_code=404, detail="Employee not found.")

    activity = db.query(ActivityModel).filter(ActivityModel.Activity_Id == data.activity_id).first()
    if not activity:
        raise HTTPException(status_code=404, detail="Target Activity does not exist.")

    emp_id = cast(int, employee.EMP_ID)
    emp_name = cast(str, employee.EMP_Name)
    activity_id = cast(int, activity.Activity_Id)
    task_id = cast(int, activity.Task_Id)

    # 1. Verify ownership for ALL report types
    assignment = (
        db.query(AssignmentModel)
        .filter(
            AssignmentModel.Activity_Id == data.activity_id,
            AssignmentModel.Employee_Id == data.emp_id,
        )
        .first()
    )
    if not assignment:
        raise HTTPException(
            status_code=403,
            detail="Unauthorized: You do not have an active Assignment for this Activity.",
        )

    has_supervisor = False
    if data.is_assignment_submission:
        # 2. Enforce Step_Dependency prerequisite gate
        current_step_id = cast(int, activity.Step_Id)
        prereq_rows = (
            db.query(StepDependencyModel)
            .filter(StepDependencyModel.Step_Id == current_step_id)
            .all()
        )
        prereq_step_ids = [cast(int, row.Depends_On_Step_Id) for row in prereq_rows]

        if prereq_step_ids:
            prereq_activities = (
                db.query(ActivityModel, StepModel)
                .join(StepModel, ActivityModel.Step_Id == StepModel.STEP_ID)
                .filter(
                    ActivityModel.Task_Id == task_id,
                    ActivityModel.Step_Id.in_(prereq_step_ids),
                )
                .all()
            )
            unfinished = [
                f"{cast(str, st.Step_Name)} ({cast(str, act.Status)})"
                for act, st in prereq_activities
                if str(getattr(act, "Status", "")) not in ("Completed", "Done")
            ]
            if unfinished:
                raise HTTPException(
                    status_code=400,
                    detail=(
                        "Cannot submit yet: prerequisite step(s) must be Completed/Done first: "
                        + ", ".join(unfinished)
                    ),
                )

        # 3. Check if any Supervisor is assigned to this Activity_Id
        has_supervisor = (
            db.query(AssignmentModel)
            .filter(
                AssignmentModel.Activity_Id == data.activity_id,
                AssignmentModel.Role.ilike("supervisor"),
            )
            .first()
            is not None
        )

        if has_supervisor:
            setattr(activity, "Status", "In Progress")
        else:
            setattr(activity, "Status", "Completed")
            setattr(activity, "End", datetime.now(timezone.utc))
    else:
        if str(getattr(activity, "Status", "")) == "Scheduled":
            setattr(activity, "Status", "In Progress")

    try:
        new_report = ReportModel(
            EMP_ID=data.emp_id,
            Activity_Id=data.activity_id,
            Report_Type=data.report_type,
            Report_Content=data.report_content,
        )
        db.add(new_report)
        task = db.query(TaskModel).filter(TaskModel.Task_Id == task_id).first()
        if task:
            create_report_notifications(db, task, employee, data.report_type)
        db.commit()
        db.refresh(new_report)

        report_id = cast(int, new_report.Reports_Id)
        log_audit_event(
            "report.submitted",
            actor_id=emp_id,
            actor_name=emp_name,
            target_type="activity",
            target_id=activity_id,
            details={
                "report_id": report_id,
                "report_type": data.report_type,
                "task_id": task_id,
            },
        )

        return {
            "status": "success",
            "report_id": report_id,
            "activity_id": data.activity_id,
            "activity_status": cast(str, activity.Status),
            "message": (
                "Submission logged; awaiting Supervisor approval."
                if data.is_assignment_submission and has_supervisor
                else "Activity marked Completed!"
                if data.is_assignment_submission
                else "General activity report logged successfully."
            ),
        }

    except Exception as error:
        db.rollback()
        raise HTTPException(status_code=500, detail=f"Failed to submit report: {str(error)}")


@router.patch("/verify", status_code=status.HTTP_200_OK)
def verify_activity_step(data: StepVerifyRequest, db: Session = Depends(get_db)):
    """Record an assigned supervisor's approval or rejection of an activity."""
    reviewer = db.query(EmployeeModel).filter(EmployeeModel.EMP_ID == data.supervisor_id).first()
    if not reviewer:
        raise HTTPException(status_code=404, detail="Reviewer employee record not found.")

    reviewer_id = cast(int, reviewer.EMP_ID)
    reviewer_name = cast(str, reviewer.EMP_Name)

    is_step_supervisor = (
        db.query(AssignmentModel)
        .filter(
            AssignmentModel.Activity_Id == data.activity_id,
            AssignmentModel.Employee_Id == data.supervisor_id,
            AssignmentModel.Role.ilike("supervisor"),
        )
        .first()
    )

    if not is_step_supervisor:
        raise HTTPException(
            status_code=403,
            detail="Unauthorized: Only an employee assigned as 'Supervisor' on this Activity can approve it.",
        )

    activity = db.query(ActivityModel).filter(ActivityModel.Activity_Id == data.activity_id).first()
    if not activity:
        raise HTTPException(status_code=404, detail="Activity not found.")

    activity_id = cast(int, activity.Activity_Id)
    task_id = cast(int, activity.Task_Id)

    try:
        if data.approved:
            setattr(activity, "Status", "Completed")
            setattr(activity, "End", datetime.now(timezone.utc))
        else:
            setattr(activity, "Status", "In Progress")
            setattr(activity, "End", None)

        if data.review_note:
            audit_report = ReportModel(
                EMP_ID=data.supervisor_id,
                Activity_Id=data.activity_id,
                Report_Type="Verification" if data.approved else "Rejection",
                Report_Content=data.review_note,
            )
            db.add(audit_report)
            task = db.query(TaskModel).filter(TaskModel.Task_Id == task_id).first()
            if task:
                create_report_notifications(
                    db,
                    task,
                    reviewer,
                    "Verification" if data.approved else "Rejection",
                )

        db.commit()
        log_audit_event(
            "activity.reviewed" if data.approved else "activity.rejected",
            actor_id=reviewer_id,
            actor_name=reviewer_name,
            target_type="activity",
            target_id=activity_id,
            details={"task_id": task_id, "approved": data.approved},
        )

        return {
            "status": "success",
            "activity_id": data.activity_id,
            "new_activity_status": cast(str, activity.Status),
            "end_timestamp": activity.End,
        }

    except Exception as error:
        db.rollback()
        raise HTTPException(status_code=500, detail=f"Verification failed: {str(error)}")


@router.patch("/ceo-signoff", status_code=status.HTTP_200_OK)
def ceo_final_signoff(
    data: CeoSignOffRequest,
    ceo: EmployeeModel = Depends(get_acting_ceo),
    db: Session = Depends(get_db),
):
    """Mark completed activities as fully signed off by a CEO."""
    ceo_id = cast(int, ceo.EMP_ID)
    ceo_name = cast(str, ceo.EMP_Name)

    try:
        updated_ids: list[int] = []
        for act_id in data.activity_ids:
            activity = db.query(ActivityModel).filter(ActivityModel.Activity_Id == act_id).first()
            if not activity:
                raise HTTPException(status_code=404, detail=f"Activity ID {act_id} not found.")
            current_status = str(getattr(activity, "Status", ""))
            if current_status != "Completed":
                raise HTTPException(
                    status_code=400,
                    detail=f"Activity ID {act_id} is '{current_status}' and must be 'Completed' before marking 'Done'.",
                )
            setattr(activity, "Status", "Done")
            updated_ids.append(act_id)

        db.commit()
        log_audit_event(
            "activity.ceo_signoff",
            actor_id=ceo_id,
            actor_name=ceo_name,
            target_type="activities",
            details={"activity_ids": updated_ids},
        )
        return {
            "status": "success",
            "message": f"Marked {len(updated_ids)} activity/activities as Done.",
            "done_activity_ids": updated_ids,
        }
    except HTTPException:
        db.rollback()
        raise
    except Exception as error:
        db.rollback()
        raise HTTPException(status_code=500, detail=f"Final sign-off failed: {str(error)}")


@router.get("/task/{task_id}/activities")
def get_activities_for_task(
    task_id: int,
    emp_id: Optional[int] = None,
    db: Session = Depends(get_db),
):
    """Return activities (with step name and status) for a given Task_Id, optionally filtered to one employee."""
    query = (
        db.query(ActivityModel, StepModel)
        .join(StepModel, ActivityModel.Step_Id == StepModel.STEP_ID)
        .filter(ActivityModel.Task_Id == task_id)
    )

    if emp_id is not None:
        query = query.join(
            AssignmentModel,
            AssignmentModel.Activity_Id == ActivityModel.Activity_Id,
        ).filter(AssignmentModel.Employee_Id == emp_id)

    rows = query.order_by(ActivityModel.Activity_Id.asc()).all()

    return {
        "task_id": task_id,
        "activities": [
            {
                "activity_id": cast(int, act.Activity_Id),
                "step_id": cast(int, act.Step_Id),
                "step_name": cast(str, step.Step_Name),
                "status": cast(str, act.Status),
            }
            for act, step in rows
        ],
    }


@router.get("/activity/{activity_id}")
def get_activity_reports(activity_id: int, db: Session = Depends(get_db)):
    """Return reports submitted for one activity in chronological order."""
    reports = (
        db.query(ReportModel)
        .filter(ReportModel.Activity_Id == activity_id)
        .order_by(ReportModel.Creation_Date.asc())
        .all()
    )

    return {
        "activity_id": activity_id,
        "total_reports": len(reports),
        "reports": [
            {
                "report_id": cast(int, report.Reports_Id),
                "author_emp_id": cast(int, report.EMP_ID),
                "type": cast(str, report.Report_Type),
                "content": cast(str, report.Report_Content),
                "created_at": report.Creation_Date,
            }
            for report in reports
        ],
    }