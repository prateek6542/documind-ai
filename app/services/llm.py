
import requests

from app.config import (
    OLLAMA_BASE_URL,
    OLLAMA_MODEL,
    OLLAMA_TIMEOUT,
)


class LLMService:
    """
    Communicate with a locally running Ollama model.
    """

    def __init__(self):
        self.api_url = (
            f"{OLLAMA_BASE_URL.rstrip('/')}/api/generate"
        )
        self.model = OLLAMA_MODEL
        self.timeout = OLLAMA_TIMEOUT

    def generate_response(
        self,
        prompt: str,
        temperature: float = 0.2,
    ) -> str:
        """
        Generate a response using the configured LLM.
        """

        if not isinstance(prompt, str):
            raise TypeError("Prompt must be a string.")

        if not prompt.strip():
            raise ValueError("Prompt cannot be empty.")

        if (
            not isinstance(temperature, (int, float))
            or isinstance(temperature, bool)
        ):
            raise TypeError("Temperature must be a number.")

        if not 0 <= temperature <= 2:
            raise ValueError(
                "Temperature must be between 0 and 2."
            )

        payload = {
            "model": self.model,
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": temperature,
            },
        }

        try:
            response = requests.post(
                self.api_url,
                json=payload,
                timeout=self.timeout,
            )

            response.raise_for_status()

            result = response.json()

            generated_text = result.get("response", "")

            if not isinstance(generated_text, str):
                raise ValueError(
                    "Invalid response received from Ollama."
                )

            if not generated_text.strip():
                raise ValueError(
                    "The LLM returned an empty response."
                )

            return generated_text.strip()

        except requests.exceptions.Timeout as exc:
            raise RuntimeError(
                "Ollama request timed out."
            ) from exc

        except requests.exceptions.ConnectionError as exc:
            raise RuntimeError(
                "Could not connect to Ollama. "
                "Make sure Ollama is running."
            ) from exc

        except requests.exceptions.HTTPError as exc:
            raise RuntimeError(
                f"Ollama API returned an HTTP error: {exc}"
            ) from exc

        except requests.exceptions.RequestException as exc:
            raise RuntimeError(
                f"Ollama request failed: {exc}"
            ) from exc


# Reusable service instance.
llm_service = LLMService()
