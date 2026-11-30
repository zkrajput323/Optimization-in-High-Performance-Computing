"""Development environment smoke test."""
from src import project_name


def main() -> None:
    print(f"{project_name()}: Python environment is ready.")


if __name__ == "__main__":
    main()
