"""Smoke test for NVIDIA NIM connectivity via ChatNVIDIA."""

from app.agent.llm import get_llm


def main() -> None:
    print("\nConnecting to NVIDIA NIM...")
    llm = get_llm()
    response = llm.invoke(
        "You are a recruitment market research assistant. "
        "Explain your role in one sentence."
    )
    print("\nNVIDIA NIM RESPONSE:")
    print(response.content)
    print("\nLLM CONNECTION SUCCESSFUL!")


if __name__ == "__main__":
    main()
