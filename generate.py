# generate.py

import torch


import torch


class Generator:
    def __init__(self, model, tokenizer, device=None):
        self.model = model
        self.tokenizer = tokenizer
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device
        self.model.to(self.device)
        self.model.eval()

    def apply_repetition_penalty(self, logits, generated_ids, penalty=1.0):
        if penalty <= 1.0:
            return logits
        used_tokens = set(generated_ids.tolist())
        for token_id in used_tokens:
            logits[:, token_id] /= penalty
        return logits

    # Tương tự, lùi lề tất cả các hàm top_k_filter, top_p_filter, sample_token, v.v. vào đây...
    # ========================================================
    # Top-K
    # ========================================================

    def top_k_filter(
        self,
        logits,
        k=None
    ):

        if (
            k is None
            or
            k <= 0
        ):
            return logits

        values, _ = torch.topk(
            logits,
            k
        )

        threshold = values[
            :,
            -1
        ].unsqueeze(-1)

        logits = torch.where(

            logits < threshold,

            torch.full_like(
                logits,
                -1e9
            ),

            logits

        )

        return logits

    # ========================================================
    # Top-P
    # ========================================================

    def top_p_filter(
        self,
        logits,
        p=1.0
    ):

        if p >= 1.0:
            return logits

        probs = torch.softmax(
            logits,
            dim=-1
        )

        sorted_probs, sorted_idx = torch.sort(

            probs,

            descending=True

        )

        cumulative_probs = torch.cumsum(

            sorted_probs,

            dim=-1

        )

        remove_mask = (
            cumulative_probs > p
        )

        remove_mask[..., 1:] = (
            remove_mask[..., :-1]
        ).clone()

        remove_mask[..., 0] = False

        sorted_probs[
            remove_mask
        ] = 0

        filtered = torch.zeros_like(
            probs
        )

        filtered.scatter_(

            -1,

            sorted_idx,

            sorted_probs

        )

        logits = torch.log(
            filtered + 1e-12
        )

        return logits

    # ========================================================
    # Sampling
    # ========================================================

    @torch.no_grad()
    def sample_token(
        self,
        logits,
        temperature=1.0,
        top_k=None,
        top_p=1.0
    ):

        temperature = max(
            temperature,
            1e-6
        )

        logits = (
            logits
            / temperature
        )

        logits = self.top_k_filter(
            logits,
            top_k
        )

        logits = self.top_p_filter(
            logits,
            top_p
        )

        probs = torch.softmax(
            logits,
            dim=-1
        )

        next_id = torch.multinomial(
            probs,
            num_samples=1
        )

        return next_id.squeeze(-1)

    # ========================================================
    # Next Token
    # ========================================================

    @torch.no_grad()
    def next_token(
        self,
        input_ids,
        temperature=1.0,
        top_k=None,
        top_p=1.0,
        repetition_penalty=1.0
    ):

        logits = self.model(
            input_ids
        )

        logits = logits[
            :,
            -1,
            :
        ]

        logits = (
            self.apply_repetition_penalty(

                logits,

                input_ids[0],

                repetition_penalty

            )
        )

        return self.sample_token(

            logits,

            temperature=temperature,

            top_k=top_k,

            top_p=top_p

        )

    # ========================================================
    # Generate
    # ========================================================

    @torch.no_grad()
    def generate(
        self,
        prompt,
        max_new_tokens=100,
        temperature=1.0,
        top_k=50,
        top_p=0.95,
        repetition_penalty=1.1,
        stop_strings=None,
        add_bos=True
    ):

        ids = self.tokenizer.encode(

            prompt,

            add_bos=add_bos

        )

        ids = torch.tensor(

            [ids],

            dtype=torch.long,

            device=self.device

        )

        for _ in range(
            max_new_tokens
        ):

            next_id = self.next_token(

                ids,

                temperature=temperature,

                top_k=top_k,

                top_p=top_p,

                repetition_penalty=repetition_penalty

            )

            ids = torch.cat(

                [

                    ids,

                    next_id.unsqueeze(
                        1
                    )

                ],

                dim=1

            )

            if (
                next_id.item()
                ==
                self.tokenizer.eos_id
            ):
                break

        output_ids = (

            ids[0]

            .cpu()

            .tolist()

        )

        text = self.tokenizer.decode(
            output_ids
        )

        if stop_strings is not None:

            for stop in stop_strings:

                if stop in text:

                    pos = text.find(
                        stop
                    )

                    text = text[:pos]

        return text

    # ========================================================
    # Streaming
    # ========================================================

    @torch.no_grad()
    def stream_generate(
        self,
        *args,
        **kwargs
    ):

        text = self.generate(
            *args,
            **kwargs
        )

        for ch in text:

            yield ch
