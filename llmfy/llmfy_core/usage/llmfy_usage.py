import os
import re
import threading
import warnings
from typing import Any

from llmfy.exception.llmfy_exception import LLMfyException
from llmfy.llmfy_core.llms.anthropic.anthropic_pricing_list import ANTHROPIC_PRICING
from llmfy.llmfy_core.llms.bedrock.bedrock_pricing_list import BEDROCK_PRICING
from llmfy.llmfy_core.llms.google.googleai_pricing_list import GOOGLEAI_PRICING
from llmfy.llmfy_core.llms.model_pricing import ModelPricing
from llmfy.llmfy_core.llms.openai.openai_pricing_list import OPENAI_PRICING
from llmfy.llmfy_core.model_backend import ModelBackend
from llmfy.llmfy_core.service_provider import ServiceProvider
from llmfy.llmfy_core.service_type import ServiceType

# One tracker can be updated from several threads at once (e.g. parallel sync
# FlowEngine nodes). Module-level rather than per-instance so `LLMfyUsage`
# stays picklable and deep-copyable.
_UPDATE_LOCK = threading.Lock()


class LLMfyUsage:
    """
    LLMfyUsage class.

    Count all provider token usage.

    Usage in `OpenAIChatModel`, `openai_usage_tracker` and `track_openai_usage`
    """

    def __init__(
        self,
        openai_pricing: dict[str, Any] | None = None,
        bedrock_pricing: dict[str, Any] | None = None,
        googleai_pricing: dict[str, Any] | None = None,
        anthropic_pricing: dict[str, Any] | None = None,
    ):
        if openai_pricing:
            if not self.__is_valid_openai_pricing_structure(openai_pricing):
                error = """
				Please provide the right pricing structure for openai, example:
				```
				{
					"gpt-4o": {
						"input": 2.50,
						"output": 10.00,
						"token_unit": 1_000_000
					},
					"gpt-4o-mini": {
						"input": 0.15,
						"output": 0.60,
						"token_unit": 1_000_000
					},
					"gpt-3.5-turbo": {
						"input": 0.05,
						"output": 1.50,
						"token_unit": 1_000_000
					}
				}
				```
				"""
                raise LLMfyException(error)

        if googleai_pricing:
            if not self.__is_valid_googleai_pricing_structure(googleai_pricing):
                error = """
				Please provide the right pricing structure for googleai, example:

				```
				{
					"gemini-2.0-flash": {
						"input": 0.10,
						"output": 0.40,
						"token_unit": 1_000_000
					},
                    "gemini-3-flash-preview": {
                        "input": {
                            "default": 0.50,
                            "text": 0.50,
                            "image": 0.50,
                            "video": 0.50,
                            "audio": 1.00,
                        },
                        "output": 3.00,
                        "token_unit": 1_000_000
                    },
					"gemini-2.5-pro": {
                        "input": 1.25,
                        "output": 10.00,
                        "input_high": 2.50,
                        "output_high": 15.00,
                        "threshold": 200000,
                        "token_unit": 1_000_000
                    },
				}
				```
				"""
                raise LLMfyException(error)

        if bedrock_pricing:
            if not self.__is_valid_bedrock_pricing_structure(bedrock_pricing):
                error = """
                Please provide the right pricing structure for bedrock, example:
                ```
                {
                    "anthropic.claude-3-5-sonnet-20240620-v1:0": {
                        "us-east-1": {
                            "region": "US East (N. Virginia)",
                            "input": 3.00,
                            "output": 15.00,
                            "token_unit": 1_000_000,
                        },
                        "us-west-2": {
                            "region": "US West (Oregon)",
                            "input": 3.00,
                            "output": 15.00,
                            "token_unit": 1_000_000,
                        },
                    },
                    "anthropic.claude-3-5-sonnet-20241022-v2:0": {
                        "us-east-1": {
                            "region": "US East (N. Virginia)",
                            "input": 3.00,
                            "output": 15.00,
                            "token_unit": 1_000_000,
                        },
                        "us-west-2": {
                            "region": "US West (Oregon)",
                            "input": 3.00,
                            "output": 15.00,
                            "token_unit": 1_000_000,
                        },
                    }
                }
                ```
                """
                raise LLMfyException(error)

        if anthropic_pricing:
            if not self.__is_valid_anthropic_pricing_structure(anthropic_pricing):
                error = """
				Please provide the right pricing structure for anthropic, example:
				```
				{
					"claude-sonnet-5": {
						"input": 3.30,
						"output": 16.50,
						"token_unit": 1_000_000
					},
					"claude-opus-5": {
						"input": 5.50,
						"output": 27.50,
						"token_unit": 1_000_000
					}
				}
				```
				"""
                raise LLMfyException(error)

        self.total_request: int = 0
        self.output_tokens: int = 0
        self.input_tokens: int = 0
        self.total_tokens: int = 0
        self.total_cost: float = 0.0
        self.cache_read_tokens: int = 0
        self.cache_write_tokens: int = 0
        self.raw_usages: list[dict[str, int]] = []
        self.openai_pricing: dict[str, ModelPricing] = (
            self._load_openai_pricing(pricing_source=openai_pricing or OPENAI_PRICING)
            or {}
        )
        self.bedrock_pricing: dict[str, dict[str, ModelPricing]] = (
            self._load_bedrock_pricing(
                pricing_source=bedrock_pricing or BEDROCK_PRICING
            )
            or {}
        )
        self.googleai_pricing: dict[str, dict[str, Any]] = (
            self._load_googleai_pricing(
                pricing_source=googleai_pricing or GOOGLEAI_PRICING
            )
            or {}
        )
        self.anthropic_pricing: dict[str, ModelPricing] = (
            self._load_anthropic_pricing(
                pricing_source=anthropic_pricing or ANTHROPIC_PRICING
            )
            or {}
        )
        self.details: list[dict[str, Any]] = []

    def to_dict(self):
        return {
            "total_request": self.total_request,
            "tokens": {
                "total_tokens": self.total_tokens,
                "input_tokens": self.input_tokens,
                "output_tokens": self.output_tokens,
            },
            "costs": {
                "total_cost": self.total_cost,
                "total_cost_formatted": self.__format_trimmed_float(self.total_cost),
            },
            "cache": {
                "cache_read_tokens": self.cache_read_tokens,
                "cache_write_tokens": self.cache_write_tokens,
            },
            "details": self.details,
        }

    def __repr__(self) -> str:
        # rounded_up = math.ceil(self.total_cost * 1000000) / 1000000
        cache_section = ""
        if self.cache_read_tokens or self.cache_write_tokens:
            cache_section = (
                f"Cache:\n"
                f"\tCache Read Tokens: {self.cache_read_tokens}\n"
                f"\tCache Write Tokens: {self.cache_write_tokens}\n"
            )

        return (
            f"\n------------------\n"
            f"USAGE: \n\n"
            f"Total Tokens: {self.total_tokens}\n"
            f"\tInput Tokens: {self.input_tokens}\n"
            f"\tOutput Tokens: {self.output_tokens}\n"
            f"Total Requests: {self.total_request}\n"
            # f"Total Cost (USD): ${rounded_up:.6f}"
            f"Total Cost (USD): ${self.total_cost}\n"
            f"Total Cost (USD formatted): ${self.__format_trimmed_float(self.total_cost)}\n"
            + (cache_section if cache_section else "")
            + "\nRequest Details:\n"
            + "\n".join(
                f"{i + 1}. {detail['model']} "
                f"\n\tprovider: {detail['provider']} "
                + (f"\n\tbackend: {detail.get('backend')} " if detail.get('backend') else "")
                + f"\n\ttype: {detail['type']} "
                f"\n\tinput_tokens: {detail['input_tokens']} "
                f"\n\toutput_tokens: {detail['output_tokens']} "
                f"\n\ttotal_tokens: {detail['total_tokens']} "
                f"\n\tinput_price: {detail['input_price']} "
                f"\n\toutput_price: {detail['output_price']} "
                f"\n\ttoken_unit: {detail['token_unit']} "
                f"\n\ttotal_cost (USD): {detail['total_cost']} "
                f"\n\ttotal_cost (USD formatted): {self.__format_trimmed_float(detail.get('total_cost', 0))}"
                + (f"\n\tcache_read_tokens: {detail.get('cache_read_tokens')}" if detail.get('cache_read_tokens') else "")
                + (f"\n\tcache_write_tokens: {detail.get('cache_write_tokens')}" if detail.get('cache_write_tokens') else "")
                + "\n"
                for i, detail in enumerate(self.details)
            )
            + "\n------------------\n"
        )

    def __format_trimmed_float(self, value: float) -> str:
        """
        Format a float with up to 9 decimal places,
        trimming unnecessary trailing zeros.
        """
        formatted = f"{value:.9f}"
        if "." in formatted:
            formatted = formatted.rstrip("0").rstrip(".")
        return formatted

    def __is_valid_openai_pricing_structure(self, pricing: Any) -> bool:
        if not isinstance(pricing, dict):
            return False
        for outer_dict in pricing.values():
            if not isinstance(outer_dict, dict):
                return False
            for value in outer_dict.values():
                if not isinstance(value, (float, int)):
                    return False
        return True

    def __is_valid_googleai_pricing_structure(self, pricing: Any) -> bool:
        """Validates Google AI pricing structures.

        Supported formats (can be combined):
          - Flat:          input is float
          - Per-type:      input is dict with "default" key and optional type keys
          - Tiered:        has threshold, input_high, output_high
          - Tiered+typed:  input/input_high are both dicts
        """
        if not isinstance(pricing, dict):
            return False

        for model_pricing in pricing.values():
            if not isinstance(model_pricing, dict):
                return False
            if "input" not in model_pricing or "output" not in model_pricing:
                return False

            # Validate input: float or per-type dict
            inp = model_pricing["input"]
            if isinstance(inp, dict):
                if "default" not in inp:
                    return False  # per-type dict must have a "default" fallback
                for v in inp.values():
                    if not isinstance(v, (float, int)):
                        return False
            elif not isinstance(inp, (float, int)):
                return False

            # output must be numeric
            if not isinstance(model_pricing["output"], (float, int)):
                return False

            # Tiered keys: all three must be present if any one is
            tier_keys = {"input_high", "output_high", "threshold"}
            present_tier_keys = tier_keys & model_pricing.keys()
            if present_tier_keys and present_tier_keys != tier_keys:
                return False

            if "input_high" in model_pricing:
                inp_high = model_pricing["input_high"]
                if isinstance(inp_high, dict):
                    if "default" not in inp_high:
                        return False
                    for v in inp_high.values():
                        if not isinstance(v, (float, int)):
                            return False
                elif not isinstance(inp_high, (float, int)):
                    return False

                if not isinstance(model_pricing["output_high"], (float, int)):
                    return False
                if not isinstance(model_pricing["threshold"], (float, int)):
                    return False

        return True

    def __is_valid_bedrock_pricing_structure(self, pricing: Any) -> bool:
        # First check if it's a dictionary
        if not isinstance(pricing, dict):
            return False

        # Check first level values are dictionaries
        for outer_dict in pricing.values():
            if not isinstance(outer_dict, dict):
                return False

            # Check second level values are dictionaries
            for inner_dict in outer_dict.values():
                if not isinstance(inner_dict, dict):
                    return False

        return True

    def __is_valid_anthropic_pricing_structure(self, pricing: Any) -> bool:
        if not isinstance(pricing, dict):
            return False
        for outer_dict in pricing.values():
            if not isinstance(outer_dict, dict):
                return False
            for value in outer_dict.values():
                if not isinstance(value, (float, int)):
                    return False
        return True

    def _load_openai_pricing(
        self,
        pricing_source: dict[str, dict[str, Any]],
    ) -> dict[str, ModelPricing]:
        """
        Load openai pricing from dictionary.

        Price per 1M tokens for different models (USD)
        - https://platform.openai.com/docs/pricing
        """
        pricing_data = pricing_source
        return {
            model: ModelPricing(
                token_input=data["input"],
                token_output=data["output"],
                token_unit=data.get("token_unit", 1_000_000),
                cache_read=data.get("cache_read"),
                cache_write=data.get("cache_write"),
            )
            for model, data in pricing_data.items()
        }

    def _load_bedrock_pricing(
        self,
        pricing_source: dict[str, dict[str, dict[str, Any]]],
    ) -> dict[str, dict[str, ModelPricing]]:
        """
        Load bedrock pricing from dictionary.

        Price per 1K tokens for different models (USD)
        - https://aws.amazon.com/bedrock/pricing/
        - https://aws.amazon.com/bedrock/pricing/
        - https://docs.aws.amazon.com/AmazonRDS/latest/UserGuide/Concepts.RegionsAndAvailabilityZones.html
        """
        pricing_data = pricing_source
        return {
            model: {
                region: ModelPricing(
                    token_input=pricing["input"],
                    token_output=pricing["output"],
                    token_unit=pricing.get("token_unit", 1_000),
                    cache_read=pricing.get("cache_read"),
                    cache_write=pricing.get("cache_write"),
                )
                for region, pricing in regions.items()
            }
            for model, regions in pricing_data.items()
        }

    def _load_anthropic_pricing(
        self,
        pricing_source: dict[str, dict[str, Any]],
    ) -> dict[str, ModelPricing]:
        """
        Load anthropic pricing from dictionary.

        Price per 1M tokens for different models (USD)
        - https://platform.claude.com/docs/en/about-claude/pricing
        """
        pricing_data = pricing_source
        return {
            model: ModelPricing(
                token_input=data["input"],
                token_output=data["output"],
                token_unit=data.get("token_unit", 1_000_000),
                cache_read=data.get("cache_read"),
                cache_write=data.get("cache_write"),
            )
            for model, data in pricing_data.items()
        }

    def _load_googleai_pricing(
        self,
        pricing_source: dict[str, dict[str, Any]],
    ) -> dict[str, dict[str, Any]]:
        """
        Load Google AI pricing from dictionary.

        Supports both flat and tiered pricing structures.
        Price per 1M tokens for different models (USD)
        - https://ai.google.dev/pricing
        """
        return dict(pricing_source)

    def update(
        self,
        type: ServiceType,
        model: str,
        usage: dict[str, int],
        backend: ModelBackend | None = None,
        provider: ServiceProvider | None = None,
    ) -> None:
        """
        Update usage statistics and calculate price.

        Args:
            type (ServiceType): LLM or EMBEDDING.
            model (str): Model name
            usage (Dict[str, int]): Dictionary containing token counts
            backend (ModelBackend, optional): Model backend (implementation path).
                Required for `ServiceType.LLM` — distinguishes API variants of the
                same vendor (e.g. OpenAI Chat Completions vs Responses) that need
                different parsing/pricing logic.
            provider (ServiceProvider, optional): Vendor-level identity. Required
                for `ServiceType.EMBEDDING` — embedding models have no API-variant
                split, so dispatch only needs to know the vendor.
        """
        with _UPDATE_LOCK:
            match type:
                case ServiceType.LLM:
                    match backend:
                        case ModelBackend.OPENAI_CHAT:
                            self.__openai_chat_update(model=model, usage=usage)
                        case ModelBackend.OPENAI_RESPONSES:
                            self.__openai_responses_update(model=model, usage=usage)
                        case ModelBackend.BEDROCK_CONVERSE:
                            self.__bedrock_converse_update(model=model, usage=usage)
                        case ModelBackend.GOOGLE_GENERATE:
                            self.__googleai_update(model=model, usage=usage)
                        case ModelBackend.ANTHROPIC_MESSAGES:
                            self.__anthropic_messages_update(model=model, usage=usage)
                        case _:
                            pass
                case ServiceType.EMBEDDING:
                    match provider:
                        case ServiceProvider.OPENAI:
                            self.__openai_embedding_update(model=model, usage=usage)
                        case ServiceProvider.BEDROCK:
                            self.__bedrock_embedding_update(model=model, usage=usage)
                        case ServiceProvider.GOOGLE:
                            self.__googleai_embedding_update(model=model, usage=usage)
                        case _:
                            pass
                case _:
                    pass

    def __openai_chat_update(
        self,
        model: str,
        usage: dict[str, int],
    ) -> None:
        """
        OPENAI Update usage statistics and calculate price.

        Args:
            model (str): Model name
            usage (Dict[str, int]): Dictionary containing token counts
        """
        self.raw_usages.append(usage)
        usage_dict = vars(usage) if hasattr(usage, "__dict__") else usage

        # Extract cache read/write tokens (subsets of prompt_tokens — no double-counting).
        # cached_tokens: read from cache (all models that support caching).
        # cache_write_tokens: written to cache this request (GPT-5.6+ only; billed extra).
        prompt_tokens_details = usage_dict.get("prompt_tokens_details")
        if hasattr(prompt_tokens_details, "__dict__"):
            prompt_tokens_details = vars(prompt_tokens_details)
        if isinstance(prompt_tokens_details, dict):
            cache_read_tokens = (prompt_tokens_details or {}).get("cached_tokens", 0) or 0
            cache_write_tokens = (prompt_tokens_details or {}).get("cache_write_tokens", 0) or 0
        else:
            cache_read_tokens = getattr(prompt_tokens_details, "cached_tokens", 0) or 0
            cache_write_tokens = getattr(prompt_tokens_details, "cache_write_tokens", 0) or 0

        # usage per-request
        input_tokens = usage_dict.get("prompt_tokens", 0)
        output_tokens = usage_dict.get("completion_tokens", 0)
        total_tokens = input_tokens + output_tokens

        # usage accumulation
        self.total_request += 1
        self.input_tokens += input_tokens
        self.output_tokens += output_tokens
        self.total_tokens += total_tokens
        self.cache_read_tokens += cache_read_tokens
        self.cache_write_tokens += cache_write_tokens

        # Calculate price
        price_info = None
        total_cost_per_request = 0

        if model in self.openai_pricing:
            price_info = self.openai_pricing[model]

            # prompt_tokens includes cached tokens. Split into cached, cache-write and
            # regular portions and apply the correct rate to each.
            #
            # Regular tokens     : billed at the standard input price
            # Cache-read tokens  : billed at price_info.cache_read (per-model rate — the
            #                      discount ratio differs across model generations, e.g.
            #                      50% for gpt-4o/o-series vs 10% for gpt-5.6+, so it is
            #                      not a fixed multiplier). Falls back to 50% if unset.
            # Cache-write tokens : billed at price_info.cache_write (only GPT-5.6+ charges
            #                      this, at 1.25x). Falls back to 0 (no fee) if unset.
            #
            # Reference: https://developers.openai.com/api/docs/guides/prompt-caching
            non_cached_input = input_tokens - cache_read_tokens - cache_write_tokens
            cache_read_rate = (
                price_info.cache_read
                if price_info.cache_read is not None
                else price_info.token_input * 0.50
            )
            cache_write_rate = price_info.cache_write if price_info.cache_write is not None else 0

            i_price = (non_cached_input / price_info.token_unit) * price_info.token_input
            cache_r_price = (cache_read_tokens / price_info.token_unit) * cache_read_rate
            cache_w_price = (cache_write_tokens / price_info.token_unit) * cache_write_rate
            o_price = (output_tokens / price_info.token_unit) * price_info.token_output
            total_cost_per_request = i_price + cache_r_price + cache_w_price + o_price

            # pricing accumulation
            self.total_cost += total_cost_per_request
        else:
            warnings.warn(
                "MODEL not found at specified openai pricing. You can add in custom prices with `llmfy_usage_tracker(openai_pricing=prices)`",
                stacklevel=2,
            )

        # add to details per-requestd
        self.details.append(
            {
                "model": model,
                "backend": ModelBackend.OPENAI_CHAT,
                "provider": ServiceProvider.OPENAI,
                "type": ServiceType.LLM,
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "total_tokens": total_tokens,
                "input_price": price_info.token_input if price_info else None,
                "output_price": price_info.token_output if price_info else None,
                "token_unit": price_info.token_unit if price_info else None,
                "total_cost": total_cost_per_request,
                "cache_read_tokens": cache_read_tokens,
                "cache_write_tokens": cache_write_tokens,
            }
        )
        pass

    def __openai_responses_update(
        self,
        model: str,
        usage: dict[str, int],
    ) -> None:
        """
        OpenAI Responses API update usage statistics and calculate price.

        Field names differ from Chat Completions: `input_tokens`/`output_tokens`
        instead of `prompt_tokens`/`completion_tokens`, and cache details nest
        under `input_tokens_details` instead of `prompt_tokens_details`. Priced
        against the same `self.openai_pricing` table as Chat Completions and
        embeddings — pricing is per-model, not per-endpoint.

        Args:
            model (str): Model name
            usage (Dict[str, int]): Dictionary containing token counts
        """
        self.raw_usages.append(usage)
        usage_dict = vars(usage) if hasattr(usage, "__dict__") else usage

        input_tokens_details = usage_dict.get("input_tokens_details")
        if hasattr(input_tokens_details, "__dict__"):
            input_tokens_details = vars(input_tokens_details)
        if isinstance(input_tokens_details, dict):
            cache_read_tokens = (input_tokens_details or {}).get("cached_tokens", 0) or 0
            cache_write_tokens = (input_tokens_details or {}).get("cache_write_tokens", 0) or 0
        else:
            cache_read_tokens = getattr(input_tokens_details, "cached_tokens", 0) or 0
            cache_write_tokens = getattr(input_tokens_details, "cache_write_tokens", 0) or 0

        # usage per-request
        input_tokens = usage_dict.get("input_tokens", 0)
        output_tokens = usage_dict.get("output_tokens", 0)
        total_tokens = input_tokens + output_tokens

        # usage accumulation
        self.total_request += 1
        self.input_tokens += input_tokens
        self.output_tokens += output_tokens
        self.total_tokens += total_tokens
        self.cache_read_tokens += cache_read_tokens
        self.cache_write_tokens += cache_write_tokens

        # Calculate price
        price_info = None
        total_cost_per_request = 0

        if model in self.openai_pricing:
            price_info = self.openai_pricing[model]

            # Same cache-pricing shape as Chat Completions — see __openai_update
            # for the rate-selection rationale.
            non_cached_input = input_tokens - cache_read_tokens - cache_write_tokens
            cache_read_rate = (
                price_info.cache_read
                if price_info.cache_read is not None
                else price_info.token_input * 0.50
            )
            cache_write_rate = price_info.cache_write if price_info.cache_write is not None else 0

            i_price = (non_cached_input / price_info.token_unit) * price_info.token_input
            cache_r_price = (cache_read_tokens / price_info.token_unit) * cache_read_rate
            cache_w_price = (cache_write_tokens / price_info.token_unit) * cache_write_rate
            o_price = (output_tokens / price_info.token_unit) * price_info.token_output
            total_cost_per_request = i_price + cache_r_price + cache_w_price + o_price

            # pricing accumulation
            self.total_cost += total_cost_per_request
        else:
            warnings.warn(
                "MODEL not found at specified openai pricing. You can add in custom prices with `llmfy_usage_tracker(openai_pricing=prices)`",
                stacklevel=2,
            )

        # add to details per-request
        self.details.append(
            {
                "model": model,
                "backend": ModelBackend.OPENAI_RESPONSES,
                "provider": ServiceProvider.OPENAI,
                "type": ServiceType.LLM,
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "total_tokens": total_tokens,
                "input_price": price_info.token_input if price_info else None,
                "output_price": price_info.token_output if price_info else None,
                "token_unit": price_info.token_unit if price_info else None,
                "total_cost": total_cost_per_request,
                "cache_read_tokens": cache_read_tokens,
                "cache_write_tokens": cache_write_tokens,
            }
        )
        pass

    def __openai_embedding_update(self, model: str, usage: dict) -> None:
        """
        Update usage statistics and calculate price.

        Args:
            model: Model name
            usage: usage of input token (for embedding use input token only).
        """

        def has_cross_region_inference_id(s):
            return bool(re.match(r"^.{2}\.", s))

        self.raw_usages.append(usage)
        usage_dict = vars(usage) if hasattr(usage, "__dict__") else usage

        # usage per-request
        input_tokens = usage_dict.get("prompt_tokens", 0)
        output_tokens = 0  # in embedding no output tokens usage
        total_tokens = input_tokens + output_tokens

        # usage accumulation
        self.total_request += 1
        self.input_tokens += input_tokens
        self.output_tokens += output_tokens
        self.total_tokens += total_tokens

        # Calculate price
        price_info = None
        total_cost_per_request = 0

        if model in self.openai_pricing:
            price_info = self.openai_pricing[model]
            # pricing per-request
            i_price = (input_tokens / price_info.token_unit) * price_info.token_input
            o_price = (output_tokens / price_info.token_unit) * price_info.token_output
            total_cost_per_request = i_price + o_price

            # pricing accumulation
            self.total_cost += total_cost_per_request
        else:
            warnings.warn(
                "MODEL not found at specified bedrock pricing. You can add in custom prices with `llmfy_usage_tracker(bedrock_pricing=prices)`",
                stacklevel=2,
            )

        # add to details per-request
        self.details.append(
            {
                "model": model,
                "provider": ServiceProvider.OPENAI,
                "type": ServiceType.EMBEDDING,
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "total_tokens": total_tokens,
                "input_price": price_info.token_input if price_info else None,
                "output_price": price_info.token_output if price_info else None,
                "token_unit": price_info.token_unit if price_info else None,
                "total_cost": total_cost_per_request,
            }
        )
        pass

    def __bedrock_converse_update(self, model: str, usage: dict[str, int]) -> None:
        """
        Update usage statistics and calculate price.

        Args:
            model: Model name
            usage: Dictionary containing token counts
        """

        AWS_REGION = os.getenv("AWS_BEDROCK_REGION") or ""
        MODEL = model

        self.raw_usages.append(usage)
        usage_dict = vars(usage) if hasattr(usage, "__dict__") else usage

        # usage per-request
        input_tokens = usage_dict.get("inputTokens", 0)
        output_tokens = usage_dict.get("outputTokens", 0)
        total_tokens = input_tokens + output_tokens

        # Extract cache tokens — present only when prompt_caching.enabled=True on Claude models.
        # cache_read_tokens: tokens served from cache.
        # cache_write_tokens: tokens written to cache this request (~125% input rate, separate charge).
        cache_read_tokens = usage_dict.get("cacheReadInputTokens", 0) or 0
        cache_write_tokens = usage_dict.get("cacheWriteInputTokens", 0) or 0

        # usage accumulation
        self.total_request += 1
        self.input_tokens += input_tokens
        self.output_tokens += output_tokens
        self.total_tokens += total_tokens
        self.cache_read_tokens += cache_read_tokens
        self.cache_write_tokens += cache_write_tokens

        # Calculate price
        price_info = None
        total_cost_per_request = 0

        if MODEL in self.bedrock_pricing:
            price_info = self.bedrock_pricing[MODEL][AWS_REGION]

            # inputTokens = regular (non-cached) tokens at the standard rate.
            # cacheReadInputTokens and cacheWriteInputTokens are separate billable
            # items with different rates and must be added on top.
            #
            # inputTokens          : billed at the standard input price          (1.00×)
            # cacheReadInputTokens : billed at price_info.cache_read, default 10% of input  (~0.10×)
            # cacheWriteInputTokens: billed at price_info.cache_write, default 125% of input (1.25×)
            #
            # The ratio is constant across current Claude models on Bedrock, so pricing
            # entries normally omit cache_read/cache_write and rely on these defaults —
            # they only need to be set explicitly if a model/tier deviates (e.g. extended
            # 1-hour cache TTL, which uses a 2x write premium instead of 1.25x).
            #
            # Reference: https://aws.amazon.com/bedrock/pricing/
            cache_read_rate = (
                price_info.cache_read if price_info.cache_read is not None else price_info.token_input * 0.10
            )
            cache_write_rate = (
                price_info.cache_write if price_info.cache_write is not None else price_info.token_input * 1.25
            )
            i_price = (input_tokens / price_info.token_unit) * price_info.token_input
            cache_r_price = (cache_read_tokens / price_info.token_unit) * cache_read_rate
            cache_w_price = (cache_write_tokens / price_info.token_unit) * cache_write_rate
            o_price = (output_tokens / price_info.token_unit) * price_info.token_output
            total_cost_per_request = i_price + cache_r_price + cache_w_price + o_price

            # pricing accumulation
            self.total_cost += total_cost_per_request
        else:
            warnings.warn(
                "MODEL not found at specified bedrock pricing. You can add in custom prices with `llmfy_usage_tracker(bedrock_pricing=prices)`",
                stacklevel=2,
            )

        # add to details per-request
        self.details.append(
            {
                "model": model,
                "backend": ModelBackend.BEDROCK_CONVERSE,
                "provider": ServiceProvider.BEDROCK,
                "type": ServiceType.LLM,
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "total_tokens": total_tokens,
                "input_price": price_info.token_input if price_info else None,
                "output_price": price_info.token_output if price_info else None,
                "token_unit": price_info.token_unit if price_info else None,
                "total_cost": total_cost_per_request,
                "cache_read_tokens": cache_read_tokens,
                "cache_write_tokens": cache_write_tokens,
            }
        )
        pass

    def __anthropic_messages_update(self, model: str, usage: dict[str, int]) -> None:
        """
        ANTHROPIC Update usage statistics and calculate price.

        Args:
            model (str): Model name
            usage (Dict[str, int]): input_tokens, output_tokens,
                cache_creation_input_tokens, cache_read_input_tokens
        """
        self.raw_usages.append(usage)
        usage_dict = vars(usage) if hasattr(usage, "__dict__") else usage

        # usage per-request
        input_tokens = usage_dict.get("input_tokens", 0)
        output_tokens = usage_dict.get("output_tokens", 0)
        total_tokens = input_tokens + output_tokens

        # cache_creation_input_tokens / cache_read_input_tokens are Anthropic's
        # native field names — see AnthropicMessagesPromptCachingConfig.
        cache_write_tokens = usage_dict.get("cache_creation_input_tokens", 0) or 0
        cache_read_tokens = usage_dict.get("cache_read_input_tokens", 0) or 0

        # usage accumulation
        self.total_request += 1
        self.input_tokens += input_tokens
        self.output_tokens += output_tokens
        self.total_tokens += total_tokens
        self.cache_read_tokens += cache_read_tokens
        self.cache_write_tokens += cache_write_tokens

        # Calculate price
        price_info = None
        total_cost_per_request = 0

        if model in self.anthropic_pricing:
            price_info = self.anthropic_pricing[model]

            # Native Anthropic pricing has no region dimension — flat lookup,
            # unlike __bedrock_update's self.bedrock_pricing[MODEL][REGION].
            cache_read_rate = (
                price_info.cache_read
                if price_info.cache_read is not None
                else price_info.token_input * 0.10
            )
            cache_write_rate = (
                price_info.cache_write
                if price_info.cache_write is not None
                else price_info.token_input * 1.25
            )
            i_price = (input_tokens / price_info.token_unit) * price_info.token_input
            cache_r_price = (cache_read_tokens / price_info.token_unit) * cache_read_rate
            cache_w_price = (cache_write_tokens / price_info.token_unit) * cache_write_rate
            o_price = (output_tokens / price_info.token_unit) * price_info.token_output
            total_cost_per_request = i_price + cache_r_price + cache_w_price + o_price

            # pricing accumulation
            self.total_cost += total_cost_per_request
        else:
            warnings.warn(
                "MODEL not found at specified anthropic pricing. You can add in custom prices with `llmfy_usage_tracker(anthropic_pricing=prices)`",
                stacklevel=2,
            )

        # add to details per-request
        self.details.append(
            {
                "model": model,
                "backend": ModelBackend.ANTHROPIC_MESSAGES,
                "provider": ServiceProvider.ANTHROPIC,
                "type": ServiceType.LLM,
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "total_tokens": total_tokens,
                "input_price": price_info.token_input if price_info else None,
                "output_price": price_info.token_output if price_info else None,
                "token_unit": price_info.token_unit if price_info else None,
                "total_cost": total_cost_per_request,
                "cache_read_tokens": cache_read_tokens,
                "cache_write_tokens": cache_write_tokens,
            }
        )
        pass

    def __bedrock_embedding_update(self, model: str, usage: dict) -> None:
        """
        Update usage statistics and calculate price.

        Args:
            model: Model name
            usage: usage of input token (for embedding use input token only).
        """

        AWS_REGION = os.getenv("AWS_BEDROCK_REGION") or ""
        MODEL = model

        self.raw_usages.append(usage)
        usage_dict = vars(usage) if hasattr(usage, "__dict__") else usage

        # usage per-request
        input_tokens = usage_dict.get("x-amzn-bedrock-input-token-count", 0)
        output_tokens = 0  # in embedding no output tokens usage
        total_tokens = input_tokens + output_tokens

        # usage accumulation
        self.total_request += 1
        self.input_tokens += input_tokens
        self.output_tokens += output_tokens
        self.total_tokens += total_tokens

        # Calculate price
        price_info = None
        total_cost_per_request = 0

        if MODEL in self.bedrock_pricing:
            price_info = self.bedrock_pricing[MODEL][AWS_REGION]

            # pricing per-request
            i_price = (input_tokens / price_info.token_unit) * price_info.token_input
            o_price = 0  # in embedding no output tokens usage
            total_cost_per_request = i_price + o_price

            # pricing accumulation
            self.total_cost += total_cost_per_request
        else:
            warnings.warn(
                "MODEL not found at specified bedrock pricing. You can add in custom prices with `llmfy_usage_tracker(bedrock_pricing=prices)`",
                stacklevel=2,
            )

        # add to details per-request
        self.details.append(
            {
                "model": model,
                "provider": ServiceProvider.BEDROCK,
                "type": ServiceType.EMBEDDING,
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "total_tokens": total_tokens,
                "input_price": price_info.token_input if price_info else None,
                "output_price": price_info.token_output if price_info else None,
                "token_unit": price_info.token_unit if price_info else None,
                "total_cost": total_cost_per_request,
            }
        )
        pass

    def __googleai_update(self, model: str, usage: dict[str, int]) -> None:
        """
        GOOGLEAI Update usage statistics and calculate price.

        Args:
            model (str): Model name
            usage (Dict[str, int]): Dictionary containing token counts
        """
        self.raw_usages.append(usage)
        usage_dict = vars(usage) if hasattr(usage, "__dict__") else usage

        # usage per-request
        input_tokens = usage_dict.get("prompt_token_count", 0)
        output_tokens = usage_dict.get("candidates_token_count", 0)
        total_tokens = input_tokens + output_tokens

        # Extract cache read tokens (subset of prompt_token_count — no double-counting).
        # Present when explicit caching (cached_content) is active.
        cache_read_tokens = usage_dict.get("cached_content_token_count", 0) or 0

        # usage accumulation
        self.total_request += 1
        self.input_tokens += input_tokens
        self.output_tokens += output_tokens
        self.total_tokens += total_tokens
        self.cache_read_tokens += cache_read_tokens

        # Per-type input token counts (from usage_metadata when available)
        text_tokens = usage_dict.get("text_token_count", 0)
        image_tokens = usage_dict.get("image_token_count", 0)
        video_tokens = usage_dict.get("video_token_count", 0)
        audio_tokens = usage_dict.get("audio_token_count", 0)
        has_type_breakdown = (
            text_tokens + image_tokens + video_tokens + audio_tokens
        ) > 0

        # Calculate price
        price_info = None
        total_cost_per_request = 0
        token_input_price = None
        token_output_price = None

        if model in self.googleai_pricing:
            price_info = self.googleai_pricing[model]
            token_unit = price_info.get("token_unit", 1_000_000)
            threshold = price_info.get("threshold")

            # Select tier based on total input tokens vs threshold
            if threshold and input_tokens > threshold:
                active_input_price = price_info.get("input_high", price_info["input"])
                token_output_price = price_info.get("output_high", price_info["output"])
            else:
                active_input_price = price_info["input"]
                token_output_price = price_info["output"]

            # prompt_token_count includes cached tokens. Cached tokens are billed at
            # 25% of the normal input price; non-cached tokens at the full rate.
            # Compute full i_price first, then subtract the 75% savings on cached tokens.
            #
            # cached_content_token_count is the subset of prompt_token_count served
            # from an explicit cachedContent object (GoogleAIGenerateConfig.prompt_caching.cached_content).
            # Implicit caching (Gemini 2.5+ automatic) does not populate this field.
            #
            # Reference: https://ai.google.dev/gemini-api/docs/caching
            if isinstance(active_input_price, dict) and has_type_breakdown:

                def _type_price(key: str) -> float:
                    return active_input_price.get(key, active_input_price["default"])

                i_price = (
                    (text_tokens / token_unit) * _type_price("text")
                    + (image_tokens / token_unit) * _type_price("image")
                    + (video_tokens / token_unit) * _type_price("video")
                    + (audio_tokens / token_unit) * _type_price("audio")
                )
                token_input_price = active_input_price  # dict — store as-is for details
                # Cached content is typically text; use the default rate for the discount
                cache_input_rate = active_input_price.get("default", 0)
            elif isinstance(active_input_price, dict):
                # No type breakdown available — fall back to default price
                token_input_price = active_input_price["default"]
                i_price = (input_tokens / token_unit) * token_input_price
                cache_input_rate = token_input_price
            else:
                token_input_price = active_input_price
                i_price = (input_tokens / token_unit) * token_input_price
                cache_input_rate = token_input_price

            # cache_read: explicit per-model rate if set (price_info["cache_read"]), else
            # fall back to the standard 75% discount (cached tokens billed at 25%). The
            # ratio is constant across current Gemini models, so pricing entries normally
            # omit this key and rely on the default.
            if price_info.get("cache_read") is not None:
                cache_r_price = (cache_read_tokens / token_unit) * price_info["cache_read"]
            else:
                cache_r_price = (cache_read_tokens / token_unit) * cache_input_rate * 0.25
            cache_savings = (cache_read_tokens / token_unit) * cache_input_rate - cache_r_price
            o_price = (output_tokens / token_unit) * token_output_price
            total_cost_per_request = i_price - cache_savings + o_price

            # pricing accumulation
            self.total_cost += total_cost_per_request
        else:
            warnings.warn(
                "MODEL not found at specified googleai pricing. You can add in custom prices with `llmfy_usage_tracker(googleai_pricing=prices)`",
                stacklevel=2,
            )

        # add to details per-request
        self.details.append(
            {
                "model": model,
                "backend": ModelBackend.GOOGLE_GENERATE,
                "provider": ServiceProvider.GOOGLE,
                "type": ServiceType.LLM,
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "total_tokens": total_tokens,
                "input_price": token_input_price,
                "output_price": token_output_price,
                "token_unit": price_info.get("token_unit", 1_000_000) if price_info else None,
                "total_cost": total_cost_per_request,
                "cache_read_tokens": cache_read_tokens,
            }
        )
        pass

    def __googleai_embedding_update(self, model: str, usage: dict) -> None:
        """
        Update usage statistics and calculate price.

        Args:
            model: Model name
            usage: usage of input token (for embedding use input token only).
        """
        self.raw_usages.append(usage)
        usage_dict = vars(usage) if hasattr(usage, "__dict__") else usage

        # usage per-request
        input_tokens = usage_dict.get("prompt_token_count", 0)
        output_tokens = 0  # in embedding no output tokens usage
        total_tokens = input_tokens + output_tokens

        # usage accumulation
        self.total_request += 1
        self.input_tokens += input_tokens
        self.output_tokens += output_tokens
        self.total_tokens += total_tokens

        # Calculate price
        price_info = None
        token_input_price = None
        total_cost_per_request = 0

        if model in self.googleai_pricing:
            price_info = self.googleai_pricing[model]
            token_unit = price_info.get("token_unit", 1_000_000)
            active_input_price = price_info["input"]

            if isinstance(active_input_price, dict):
                token_input_price = active_input_price["default"]
            else:
                token_input_price = active_input_price

            i_price = (input_tokens / token_unit) * token_input_price
            total_cost_per_request = i_price

            # pricing accumulation
            self.total_cost += total_cost_per_request
        else:
            warnings.warn(
                "MODEL not found at specified googleai pricing. You can add in custom prices with `llmfy_usage_tracker(googleai_pricing=prices)`",
                stacklevel=2,
            )

        # add to details per-request
        self.details.append(
            {
                "model": model,
                "provider": ServiceProvider.GOOGLE,
                "type": ServiceType.EMBEDDING,
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "total_tokens": total_tokens,
                "input_price": token_input_price,
                "output_price": None,
                "token_unit": price_info.get("token_unit", 1_000_000) if price_info else None,
                "total_cost": total_cost_per_request,
            }
        )
        pass

    def reset(self):
        """
        Reset usage statistics and calculate price.
        """
        self.total_request = 0
        self.input_tokens = 0
        self.output_tokens = 0
        self.total_tokens = 0
        self.total_cost = 0.0
        self.cache_read_tokens = 0
        self.cache_write_tokens = 0
        self.raw_usages = []
        self.details = []
