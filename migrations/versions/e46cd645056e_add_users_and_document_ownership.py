
"""add users and document ownership

Revision ID: e46cd645056e
Revises: 17b84aab3463
Create Date: 2026-12-15 19:10:34.855373

"""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


revision: str = "e46cd645056e"
down_revision: Union[str, Sequence[str], None] = "17b84aab3463"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Create users table and add document ownership."""

    op.create_table(
        "users",
        sa.Column("user_id", sa.String(length=32), nullable=False),
        sa.Column("email", sa.String(length=255), nullable=False),
        sa.Column("hashed_password", sa.String(length=255), nullable=False),
        sa.Column("role", sa.String(length=20), nullable=False),
        sa.Column("is_active", sa.Boolean(), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            nullable=False,
        ),
        sa.PrimaryKeyConstraint("user_id"),
    )

    op.create_index(
        "ix_users_email",
        "users",
        ["email"],
        unique=True,
    )

    op.create_index(
        "ix_users_user_id",
        "users",
        ["user_id"],
        unique=False,
    )

    op.add_column(
        "documents",
        sa.Column("owner_id", sa.String(length=32), nullable=True),
    )

    op.create_index(
        "ix_documents_owner_id",
        "documents",
        ["owner_id"],
        unique=False,
    )

    op.create_foreign_key(
        "fk_documents_owner_id_users",
        "documents",
        "users",
        ["owner_id"],
        ["user_id"],
        ondelete="RESTRICT",
    )


def downgrade() -> None:
    """Remove document ownership and users table."""

    op.drop_constraint(
        "fk_documents_owner_id_users",
        "documents",
        type_="foreignkey",
    )

    op.drop_index(
        "ix_documents_owner_id",
        table_name="documents",
    )

    op.drop_column("documents", "owner_id")

    op.drop_index(
        "ix_users_user_id",
        table_name="users",
    )

    op.drop_index(
        "ix_users_email",
        table_name="users",
    )

    op.drop_table("users")
