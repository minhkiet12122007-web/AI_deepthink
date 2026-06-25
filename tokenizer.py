import json
import re

from collections import Counter


# ============================================================
# BPE Tokenizer
# ============================================================

class BPETokenizer:

    def __init__(self):

        self.vocab = []

        self.merges = {}

        self.token_to_id = {}

        self.id_to_token = {}

        # ------------------------------------
        # Special Tokens
        # ------------------------------------

        self.pad_token = "<PAD>"

        self.unk_token = "<UNK>"

        self.bos_token = "<BOS>"

        self.eos_token = "<EOS>"

    # ========================================================
    # Pretokenize
    # ========================================================

    def pretokenize(
        self,
        text
    ):

        pattern = r"\w+|[^\w\s]"

        return re.findall(

            pattern,

            text.lower()

        )

    # ========================================================
    # Vocabulary Size
    # ========================================================

    @property
    def vocab_size(
        self
    ):

        return len(
            self.token_to_id
        )

    # ========================================================
    # Has Token
    # ========================================================

    def has_token(
        self,
        token
    ):

        return token in self.token_to_id

    # ========================================================
    # Token -> ID
    # ========================================================

    def token_id(
        self,
        token
    ):

        return self.token_to_id.get(

            token,

            self.token_to_id.get(
                self.unk_token,
                0
            )

        )

    # ========================================================
    # ID -> Token
    # ========================================================

    def id_token(
        self,
        idx
    ):

        return self.id_to_token.get(

            idx,

            self.unk_token

        )
    # ========================================================
    # Get Pair Statistics
    # ========================================================

    def get_stats(
        self,
        words
    ):

        pairs = Counter()

        for word, freq in words.items():

            symbols = word.split()

            for i in range(

                len(symbols) - 1

            ):

                pairs[
                    (
                        symbols[i],
                        symbols[i + 1]
                    )
                ] += freq

        return pairs

    # ========================================================
    # Merge Pair
    # ========================================================

    def merge_pair(
        self,
        pair,
        words
    ):

        merged = {}

        bigram = " ".join(
            pair
        )

        replacement = (
            pair[0]
            +
            pair[1]
        )

        for word, freq in words.items():

            new_word = word.replace(

                bigram,

                replacement

            )

            merged[new_word] = freq

        return merged

    # ========================================================
    # Train BPE
    # ========================================================

    def train(
        self,
        text,
        vocab_size=5000
    ):

        words = Counter()

        tokens = self.pretokenize(
            text
        )

        # ------------------------------------
        # Character Level Initialization
        # ------------------------------------

        for token in tokens:

            chars = (

                " ".join(token)

                + " </w>"

            )

            words[chars] += 1

        vocab = set()

        for word in words:

            vocab.update(
                word.split()
            )

        # ------------------------------------
        # BPE Merge Loop
        # ------------------------------------

        while len(vocab) < vocab_size:

            pairs = self.get_stats(
                words
            )

            if len(pairs) == 0:
                break

            best_pair = max(

                pairs,

                key=pairs.get

            )

            words = self.merge_pair(

                best_pair,

                words

            )

            merged_token = (

                best_pair[0]

                +

                best_pair[1]

            )

            vocab.add(
                merged_token
            )

            self.merges[
                best_pair
            ] = len(
                self.merges
            )

        # ------------------------------------
        # Special Tokens
        # ------------------------------------

        special_tokens = [

            self.pad_token,

            self.unk_token,

            self.bos_token,

            self.eos_token

        ]

        vocab = sorted(
            list(vocab)
        )

        vocab = (
            special_tokens
            +
            vocab
        )

        # ------------------------------------
        # Build Dictionaries
        # ------------------------------------

        self.token_to_id = {

            token: idx

            for idx, token in enumerate(
                vocab
            )

        }

        self.id_to_token = {

            idx: token

            for token, idx in self.token_to_id.items()

        }

        self.vocab = vocab

        return self

    # ========================================================
    # Train From File
    # ========================================================

    def train_file(
        self,
        path,
        vocab_size=5000,
        encoding="utf8"
    ):

        with open(

            path,

            "r",

            encoding=encoding

        ) as f:

            text = f.read()

        self.train(

            text,

            vocab_size=vocab_size

        )

        return self
    # ========================================================
    # Encode Single Word
    # ========================================================

    def encode_word(
        self,
        word
    ):

        symbols = list(word)

        symbols.append(
            "</w>"
        )

        while True:

            pairs = [

                (
                    symbols[i],
                    symbols[i + 1]
                )

                for i in range(
                    len(symbols) - 1
                )

            ]

            candidate = None

            rank = float("inf")

            for pair in pairs:

                if pair in self.merges:

                    pair_rank = (
                        self.merges[pair]
                    )

                    if pair_rank < rank:

                        rank = pair_rank
                        candidate = pair

            if candidate is None:
                break

            merged = []

            i = 0

            while i < len(symbols):

                if (

                    i < len(symbols) - 1

                    and

                    (
                        symbols[i],
                        symbols[i + 1]
                    )

                    == candidate

                ):

                    merged.append(

                        symbols[i]
                        +
                        symbols[i + 1]

                    )

                    i += 2

                else:

                    merged.append(
                        symbols[i]
                    )

                    i += 1

            symbols = merged

        return symbols

    # ========================================================
    # Encode
    # ========================================================

    def encode(
        self,
        text,
        add_bos=False,
        add_eos=False
    ):

        ids = []

        if add_bos:

            ids.append(

                self.token_id(
                    self.bos_token
                )

            )

        words = self.pretokenize(
            text
        )

        for word in words:

            pieces = self.encode_word(
                word
            )

            for piece in pieces:

                ids.append(

                    self.token_to_id.get(

                        piece,

                        self.token_id(
                            self.unk_token
                        )

                    )

                )

        if add_eos:

            ids.append(

                self.token_id(
                    self.eos_token
                )

            )

        return ids

    # ========================================================
    # Encode To Tensor
    # ========================================================

    def encode_tensor(
        self,
        text,
        add_bos=False,
        add_eos=False
    ):

        import torch

        ids = self.encode(

            text,

            add_bos=add_bos,

            add_eos=add_eos

        )

        return torch.tensor(

            ids,

            dtype=torch.long

        )

    # ========================================================
    # Batch Encode
    # ========================================================

    def batch_encode(
        self,
        texts,
        add_bos=False,
        add_eos=False
    ):

        return [

            self.encode(

                text,

                add_bos,

                add_eos

            )

            for text in texts

        ]

    # ========================================================
    # Batch Encode Tensor
    # ========================================================

    def batch_encode_tensor(
        self,
        texts,
        add_bos=False,
        add_eos=False
    ):

        import torch

        encoded = self.batch_encode(

            texts,

            add_bos,

            add_eos

        )

        max_len = max(

            len(x)

            for x in encoded

        )

        pad_id = self.token_id(
            self.pad_token
        )

        batch = []

        for ids in encoded:

            padded = (

                ids

                +

                [pad_id]

                *

                (
                    max_len
                    -
                    len(ids)
                )

            )

            batch.append(
                padded
            )

        return torch.tensor(

            batch,

            dtype=torch.long

        )
    # ========================================================
    # Decode
    # ========================================================

    def decode(
        self,
        ids,
        skip_special_tokens=True
    ):

        words = []

        current_word = ""

        for idx in ids:

            token = self.id_to_token.get(

                int(idx),

                self.unk_token

            )

            if (

                skip_special_tokens

                and

                token in [

                    self.pad_token,
                    self.unk_token,
                    self.bos_token,
                    self.eos_token

                ]

            ):

                continue

            if token.endswith("</w>"):

                current_word += token[:-4]

                words.append(
                    current_word
                )

                current_word = ""

            elif token == "</w>":

                words.append(
                    current_word
                )

                current_word = ""

            else:

                current_word += token

        if current_word:

            words.append(
                current_word
            )

        return " ".join(
            words
        )

    # ========================================================
    # Batch Decode
    # ========================================================

    def batch_decode(
        self,
        batch_ids,
        skip_special_tokens=True
    ):

        return [

            self.decode(

                ids,

                skip_special_tokens

            )

            for ids in batch_ids

        ]
    # ========================================================
    # Save
    # ========================================================

    def save(
        self,
        path
    ):

        data = {

            "vocab":
                self.vocab,

            "token_to_id":
                self.token_to_id,

            "merges":
                [

                    (
                        list(pair),
                        rank
                    )

                    for pair, rank

                    in self.merges.items()

                ]

        }

        with open(

            path,

            "w",

            encoding="utf8"

        ) as f:

            json.dump(

                data,

                f,

                ensure_ascii=False,

                indent=2

            )

    # ========================================================
    # Load
    # ========================================================

    def load(
        self,
        path
    ):

        with open(

            path,

            "r",

            encoding="utf8"

        ) as f:

            data = json.load(
                f
            )

        self.vocab = data["vocab"]

        self.token_to_id = (

            data["token_to_id"]

        )

        self.id_to_token = {

            int(v): k

            for k, v

            in self.token_to_id.items()

        }

        self.merges = {

            tuple(pair): rank

            for pair, rank

            in data["merges"]

        }

        return self
    # ========================================================
    # Save Pretrained
    # ========================================================

    def save_pretrained(
        self,
        directory
    ):

        import os

        os.makedirs(

            directory,

            exist_ok=True

        )

        self.save(

            os.path.join(

                directory,

                "tokenizer.json"

            )

        )

    # ========================================================
    # From Pretrained
    # ========================================================

    @classmethod
    def from_pretrained(
        cls,
        directory
    ):

        import os

        tokenizer = cls()

        tokenizer.load(

            os.path.join(

                directory,

                "tokenizer.json"

            )

        )

        return tokenizer
    # ========================================================
    # Pad Sequence
    # ========================================================

    def pad_sequence(
        self,
        ids,
        max_length
    ):

        pad_id = self.token_id(
            self.pad_token
        )

        if len(ids) >= max_length:

            return ids[:max_length]

        return (

            ids

            +

            [pad_id]

            *

            (
                max_length
                -
                len(ids)
            )

        )

    # ========================================================
    # Truncate
    # ========================================================

    def truncate(
        self,
        ids,
        max_length
    ):

        return ids[
            :max_length
        ]

    # ========================================================
    # Encode For Training
    # ========================================================

    def encode_for_training(
        self,
        text,
        max_length
    ):

        ids = self.encode(

            text,

            add_bos=True,

            add_eos=True

        )

        ids = self.pad_sequence(

            ids,

            max_length

        )

        return ids

    # ========================================================
    # Create Labels
    # GPT Next Token Prediction
    # ========================================================

    def create_labels(
        self,
        ids
    ):

        x = ids[:-1]

        y = ids[1:]

        return x, y
    # ========================================================
    # Tokenize File
    # ========================================================

    def tokenize_file(
        self,
        path,
        max_length=None,
        encoding="utf8"
    ):

        with open(

            path,

            "r",

            encoding=encoding

        ) as f:

            text = f.read()

        ids = self.encode(

            text,

            add_bos=True,

            add_eos=True

        )

        if max_length is not None:

            ids = self.pad_sequence(

                ids,

                max_length

            )

        return ids
    # ========================================================
    # Build Dataset
    # ========================================================

    def build_dataset(
        self,
        text,
        seq_len
    ):

        import numpy as np

        ids = self.encode(

            text,

            add_bos=True,

            add_eos=True

        )

        xs = []
        ys = []

        for i in range(

            0,

            len(ids) - seq_len - 1

        ):

            x = ids[
                i:
                i + seq_len
            ]

            y = ids[
                i + 1:
                i + seq_len + 1
            ]

            xs.append(x)

            ys.append(y)

        return (

            np.array(
                xs,
                dtype=np.int64
            ),

            np.array(
                ys,
                dtype=np.int64
            )

        )
    # ========================================================
    # Build Torch Dataset
    # ========================================================

    def build_torch_dataset(
        self,
        text,
        seq_len
    ):

        import torch

        x, y = self.build_dataset(

            text,

            seq_len

        )

        return (

            torch.tensor(
                x,
                dtype=torch.long
            ),

            torch.tensor(
                y,
                dtype=torch.long
            )

        )
    # ========================================================
    # Special Token IDs
    # ========================================================

    @property
    def pad_id(self):

        return self.token_id(
            self.pad_token
        )

    @property
    def unk_id(self):

        return self.token_id(
            self.unk_token
        )

    @property
    def bos_id(self):

        return self.token_id(
            self.bos_token
        )

    @property
    def eos_id(self):

        return self.token_id(
            self.eos_token
        )
