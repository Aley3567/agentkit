"""AgentKit CLI entry point."""

from agentkit import __version__


def main() -> None:
    print(f"AgentKit v{__version__}")
    print("Interactive agent shell coming in Phase 8.")


if __name__ == "__main__":
    main()
