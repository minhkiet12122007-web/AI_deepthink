# pipeline.py

import torch

from model import (
    from_pretrained
)

from tokenizer import (
    BPETokenizer
)

from generate import (
    Generator
)

# ============================================================
# TEXT GENERATION PIPELINE
# ============================================================


class TextGenerationPipeline:

    def __init__(
        self,
        model_dir,
        tokenizer_dir=None,
        device=None
    ):

        if device is None:

            device = (

                "cuda"

                if torch.cuda.is_available()

                else "cpu"

            )

        self.device = device

        # ----------------------------------------------------
        # Model
        # ----------------------------------------------------

        self.model = from_pretrained(

            model_dir,

            device=device

        )

        # ----------------------------------------------------
        # Tokenizer
        # ----------------------------------------------------

        if tokenizer_dir is None:

            tokenizer_dir = model_dir

        self.tokenizer = (

            BPETokenizer
            .from_pretrained(
                tokenizer_dir
            )

        )

        # ----------------------------------------------------
        # Generator
        # ----------------------------------------------------

        self.generator = Generator(

            model=self.model,

            tokenizer=self.tokenizer,

            device=self.device

        )

    # ========================================================
    # Generate
    # ========================================================

    def generate(

        self,

        prompt,

        max_new_tokens=100,

        temperature=0.7,

        top_k=50,

        top_p=0.9,

        repetition_penalty=1.0,

        stop_strings=None

    ):

        return self.generator.generate(

            prompt,

            max_new_tokens=max_new_tokens,

            temperature=temperature,

            top_k=top_k,

            top_p=top_p,

            repetition_penalty=repetition_penalty,

            stop_strings=stop_strings

        )

    # ========================================================
    # Stream
    # ========================================================

    def stream(

        self,

        prompt,

        **kwargs

    ):

        return self.generator.stream_generate(

            prompt,

            **kwargs

        )

    # ========================================================
    # Chat
    # ========================================================

    def chat(

        self,

        prompt,

        max_new_tokens=100

    ):

        answer = self.generate(

            prompt,

            max_new_tokens=max_new_tokens

        )

        print(
            answer
        )

        return answer

    # ========================================================
    # Encode
    # ========================================================

    def encode(
        self,
        text
    ):

        return self.tokenizer.encode(
            text
        )

    # ========================================================
    # Decode
    # ========================================================

    def decode(
        self,
        ids
    ):

        return self.tokenizer.decode(
            ids
        )

    # ========================================================
    # Call
    # ========================================================

    def __call__(

        self,

        prompt,

        **kwargs

    ):

        return self.generate(

            prompt,

            **kwargs

        )
