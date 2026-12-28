"""Add conversation tracking, standalone queries, rerank flags, and fact recall.

Revision ID: 0002_conversations_and_rerank
Revises: 0001_initial_schema
Create Date: 2026-12-28 13:30:00
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa

from alembic import op

revision: str = "0002_conversations_and_rerank"
down_revision: str | None = "0001_initial_schema"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.add_column("query_traces", sa.Column("conversation_id", sa.String(length=64), nullable=True))
    op.add_column("query_traces", sa.Column("standalone_query", sa.Text(), nullable=True))
    op.add_column(
        "query_traces",
        sa.Column("rerank_enabled", sa.Boolean(), nullable=False, server_default=sa.text("false")),
    )
    op.execute(
        "CREATE INDEX ix_query_traces_conv_created_desc "
        "ON query_traces (conversation_id, created_at DESC)"
    )

    op.add_column(
        "eval_runs",
        sa.Column("rerank_enabled", sa.Boolean(), nullable=False, server_default=sa.text("false")),
    )
    op.add_column(
        "eval_runs",
        sa.Column("fact_recall", sa.Float(), nullable=False, server_default="0"),
    )


def downgrade() -> None:
    op.drop_column("eval_runs", "fact_recall")
    op.drop_column("eval_runs", "rerank_enabled")

    op.drop_index("ix_query_traces_conv_created_desc", table_name="query_traces")
    op.drop_column("query_traces", "rerank_enabled")
    op.drop_column("query_traces", "standalone_query")
    op.drop_column("query_traces", "conversation_id")
