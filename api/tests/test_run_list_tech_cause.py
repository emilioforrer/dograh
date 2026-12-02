"""Top-level ``tech_cause`` on workflow run-list items.

The workflow run-list endpoint derives each item's ``tech_cause`` from the
last telephony status callback log entry that recorded it, so consumers can
read the SIP trunk response code for failed outbound ARI calls while paging
through runs without fetching every run's detail. Missing callbacks yield
``null``, which is distinct from the ``"unknown"`` string an eligible ARI
event persists when Asterisk omits the field.
"""

import pytest

WORKFLOW_DEFINITION = {
    "nodes": [
        {
            "id": "start",
            "type": "startCall",
            "position": {"x": 0, "y": 0},
            "data": {
                "name": "Start",
                "prompt": "You are a helpful assistant.",
                "is_start": True,
                "allow_interrupt": False,
                "add_global_prompt": False,
            },
        }
    ],
    "edges": [],
}


async def _make_user_and_workflow(db_session, slug: str):
    user, _ = await db_session.get_or_create_user_by_provider_id(f"{slug}_user")
    org, _ = await db_session.get_or_create_organization_by_provider_id(
        f"{slug}_org", user.id
    )
    await db_session.update_user_selected_organization(user.id, org.id)
    user = await db_session.get_user_by_id(user.id)

    workflow = await db_session.create_workflow(
        name=f"Tech cause workflow {slug}",
        workflow_definition=WORKFLOW_DEFINITION,
        user_id=user.id,
        organization_id=org.id,
    )
    return user, workflow


def _callbacks(*entries: dict) -> dict:
    return {"telephony_status_callbacks": list(entries)}


async def _create_run(db_session, user, workflow, name: str, logs: dict | None):
    return await db_session.create_workflow_run(
        name=name,
        workflow_id=workflow.id,
        mode="ari",
        user_id=user.id,
        organization_id=workflow.organization_id,
        logs=logs,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("logs", "expected"),
    [
        pytest.param(
            _callbacks(
                {"status": "failed", "ari_cause": 17},
                {"status": "failed", "tech_cause": "486"},
                {"status": "failed", "tech_cause": "503"},
            ),
            "503",
            id="last_callback_containing_the_key_wins",
        ),
        pytest.param(
            _callbacks({"status": "failed", "tech_cause": "unknown"}),
            "unknown",
            id="unknown_fallback_is_returned_verbatim",
        ),
        pytest.param(
            _callbacks({"status": "failed", "tech_cause": 480}),
            "480",
            id="legacy_numeric_value_is_stringified",
        ),
        pytest.param(
            _callbacks(
                {"status": "failed", "tech_cause": "486"},
                {"status": "failed", "tech_cause": None},
            ),
            "486",
            id="explicit_null_value_counts_as_not_recorded",
        ),
        pytest.param(
            _callbacks({"status": "failed", "ari_cause": 17}),
            None,
            id="no_callback_contains_the_key",
        ),
        pytest.param(_callbacks(), None, id="empty_callback_list"),
        pytest.param(
            {"other_log": []},
            None,
            id="logs_without_telephony_status_callbacks",
        ),
        pytest.param(None, None, id="missing_logs"),
    ],
)
async def test_run_list_items_derive_tech_cause_from_callbacks(
    db_session, logs, expected
):
    user, workflow = await _make_user_and_workflow(db_session, "tech_cause")
    run = await _create_run(db_session, user, workflow, "ARI outbound", logs)

    runs, total_count = await db_session.get_workflow_runs_by_workflow_id(
        workflow.id,
        organization_id=workflow.organization_id,
    )

    assert total_count == 1
    assert [r.id for r in runs] == [run.id]
    assert runs[0].tech_cause == expected


@pytest.mark.asyncio
async def test_run_list_items_with_and_without_tech_cause_are_independent(
    db_session,
):
    user, workflow = await _make_user_and_workflow(db_session, "tech_cause_mixed")
    recorded = await _create_run(
        db_session,
        user,
        workflow,
        "Recorded",
        _callbacks({"status": "failed", "tech_cause": "503"}),
    )
    unknown = await _create_run(
        db_session,
        user,
        workflow,
        "Unknown",
        _callbacks({"status": "failed", "tech_cause": "unknown"}),
    )
    absent = await _create_run(
        db_session,
        user,
        workflow,
        "Absent",
        _callbacks({"status": "failed"}),
    )

    runs, _ = await db_session.get_workflow_runs_by_workflow_id(
        workflow.id,
        organization_id=workflow.organization_id,
    )
    by_id = {run.id: run.tech_cause for run in runs}

    assert by_id == {
        recorded.id: "503",
        unknown.id: "unknown",
        absent.id: None,
    }


@pytest.mark.asyncio
async def test_run_list_endpoint_exposes_tech_cause_without_logs(
    db_session, test_client_factory
):
    """The list response carries a top-level tech_cause but not full logs."""
    user, workflow = await _make_user_and_workflow(db_session, "tech_cause_api")
    await _create_run(
        db_session,
        user,
        workflow,
        "Recorded",
        _callbacks(
            {"status": "failed", "ari_cause": 17, "tech_cause": "486"},
            {"status": "failed", "ari_cause": 18, "tech_cause": "503"},
        ),
    )

    async with test_client_factory(user) as client:
        response = await client.get(f"/api/v1/workflow/{workflow.id}/runs")

    assert response.status_code == 200
    body = response.json()
    assert body["total_count"] == 1
    (item,) = body["runs"]
    assert item["tech_cause"] == "503"
    # The list serializer derives the scalar from the loaded logs but never
    # adds the logs payload itself.
    assert item["logs"] is None


@pytest.mark.asyncio
async def test_run_list_endpoint_serializes_numeric_tech_cause(
    db_session, test_client_factory
):
    """A legacy numeric tech_cause serializes as a string, never a 500."""
    user, workflow = await _make_user_and_workflow(db_session, "tech_cause_numeric")
    await _create_run(
        db_session,
        user,
        workflow,
        "Numeric",
        _callbacks(
            {
                "status": "no-answer",
                "ari_cause": 19,
                "ari_cause_txt": "User alerting, no answer",
                "tech_cause": 480,
            }
        ),
    )

    async with test_client_factory(user) as client:
        response = await client.get(f"/api/v1/workflow/{workflow.id}/runs")

    assert response.status_code == 200
    (item,) = response.json()["runs"]
    assert item["tech_cause"] == "480"


@pytest.mark.asyncio
async def test_run_detail_keeps_tech_cause_nested_in_logs_only(
    db_session, test_client_factory
):
    """Detail responses expose the value via logs, with no new top-level key."""
    user, workflow = await _make_user_and_workflow(db_session, "tech_cause_detail")
    run = await _create_run(
        db_session,
        user,
        workflow,
        "Recorded",
        _callbacks({"status": "failed", "tech_cause": "503"}),
    )

    async with test_client_factory(user) as client:
        detail = await client.get(f"/api/v1/workflow/{workflow.id}/runs/{run.id}")
        runs = await client.get(f"/api/v1/workflow/{workflow.id}/runs")

    assert detail.status_code == 200
    detail_body = detail.json()
    assert "tech_cause" not in detail_body
    assert detail_body["logs"]["telephony_status_callbacks"][0]["tech_cause"] == "503"

    (item,) = runs.json()["runs"]
    assert item["tech_cause"] == "503"
