
import getpass
import re
import sys

from pwdlib import PasswordHash
from sqlalchemy import func, select, text, update
from sqlalchemy.exc import SQLAlchemyError

from app.database import SessionLocal
from app.models import Document, User


password_hash = PasswordHash.recommended()


def validate_email(email: str) -> str:
    """Normalize and validate the administrator email."""

    email = email.strip().lower()

    if len(email) > 255:
        raise ValueError("Email address is too long.")

    if not re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+", email):
        raise ValueError("Please enter a valid email address.")

    return email


def validate_password(password: str) -> None:
    """Apply minimum password requirements."""

    if len(password) < 12:
        raise ValueError("Password must contain at least 12 characters.")

    if len(password) > 128:
        raise ValueError("Password must not exceed 128 characters.")

    if not password.strip():
        raise ValueError("Password cannot be empty.")


def create_initial_admin(email: str, password: str) -> tuple[str, int]:
    """
    Create the first administrator and assign all unowned documents.

    Both operations run inside one PostgreSQL transaction.

    The users table lock prevents concurrent bootstrap attempts
    from creating multiple initial administrator accounts.
    """

    email = validate_email(email)
    validate_password(password)

    hashed_password = password_hash.hash(password)

    with SessionLocal.begin() as db:

        # Serialize bootstrap attempts and prevent concurrent user inserts
        # while checking whether the initial account already exists.
        db.execute(
            text("LOCK TABLE users IN EXCLUSIVE MODE")
        )

        existing_users = db.scalar(
            select(func.count()).select_from(User)
        )

        if existing_users:
            raise RuntimeError(
                "An account already exists. "
                "Initial administrator setup can only run once."
            )

        admin = User(
            email=email,
            hashed_password=hashed_password,
            role="admin",
            is_active=True,
        )

        db.add(admin)
        db.flush()

        # Assign all legacy documents that do not have an owner.
        result = db.execute(
            update(Document)
            .where(Document.owner_id.is_(None))
            .values(owner_id=admin.user_id)
        )

        assigned_documents = result.rowcount or 0

        admin_id = admin.user_id

    return admin_id, assigned_documents


def main() -> None:
    """Run the interactive administrator setup."""

    print("\n===================================")
    print("   DocuMind AI - Admin Setup")
    print("===================================\n")

    print("This command creates the initial administrator.")
    print("It can only be successfully executed once.\n")

    try:
        email = validate_email(
            input("Administrator email: ")
        )

        password = getpass.getpass(
            "Administrator password: "
        )

        confirm_password = getpass.getpass(
            "Confirm administrator password: "
        )

        if password != confirm_password:
            raise ValueError("Passwords do not match.")

        admin_id, assigned_documents = create_initial_admin(
            email=email,
            password=password,
        )

        print("\nAdministrator created successfully.")
        print(f"Email: {email}")
        print(f"Administrator ID: {admin_id}")
        print(f"Documents assigned: {assigned_documents}")

        print("\nInitial setup completed successfully.")

    except (ValueError, RuntimeError) as error:
        print(f"\nSetup failed: {error}")
        sys.exit(1)

    except SQLAlchemyError:
        print("\nDatabase operation failed.")
        print("The transaction was rolled back.")
        sys.exit(1)

    except KeyboardInterrupt:
        print("\nSetup cancelled.")
        sys.exit(1)


if __name__ == "__main__":
    main()
