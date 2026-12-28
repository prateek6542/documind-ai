
import getpass
import sys

from sqlalchemy import select
from sqlalchemy.exc import SQLAlchemyError

from app.database import SessionLocal
from app.models import User
from app.services.auth import hash_password


def main() -> None:
    print("\nDocuMind AI - Admin Password Reset")
    print("-" * 40)

    email = input("Admin email: ").strip().lower()

    if not email or len(email) > 255:
        print("Error: Invalid email address.")
        sys.exit(1)

    password = getpass.getpass("Enter new password: ")
    confirm_password = getpass.getpass("Confirm new password: ")

    if password != confirm_password:
        print("Error: Passwords do not match.")
        sys.exit(1)

    if len(password) < 12:
        print("Error: Password must contain at least 12 characters.")
        sys.exit(1)

    if len(password) > 128:
        print("Error: Password must not exceed 128 characters.")
        sys.exit(1)

    if not password.strip():
        print("Error: Password cannot be empty.")
        sys.exit(1)

    db = SessionLocal()

    try:
        statement = select(User).where(User.email == email)
        admin = db.scalar(statement)

        if admin is None or admin.role != "admin":
            print("Error: Administrator account not found.")
            sys.exit(1)

        admin.hashed_password = hash_password(password)

        db.commit()

        print("\nAdmin password reset successfully.")
        print(f"Account: {email}")

    except SQLAlchemyError:
        db.rollback()
        print("\nDatabase operation failed. Changes rolled back.")
        sys.exit(1)

    finally:
        db.close()


if __name__ == "__main__":
    main()
