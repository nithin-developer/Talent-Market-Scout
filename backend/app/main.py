"""Application entrypoint for the Talent Market Scout CLI."""

from app.cli.terminal import cli_app


def main() -> None:
    cli_app()


if __name__ == "__main__":
    main()
