"""
enviGraph directed graph-to-sequence model (also supporting historical
enviGraphFormer / Graph2SMILESOriginal checkpoints).

Architecture:
- Local graph encoder: GraphFeatEncoder (4-iteration D-GAT-GRU)
- Global graph encoder: AttnEncoderXL (relative graph-distance attention)
- Decoder: TransformerDecoderXL (sequence-relative self-attention, default
  decoder_rel_pos_buckets=4; falls back to standard nn.TransformerDecoder when
  relative decoder positions are disabled).
"""
import json
import math
import os
from typing import Any

import numpy as np
import torch
from sklearn.model_selection import KFold, train_test_split
from torch import Tensor, nn
from torch.utils.data import DataLoader

from envigraph.models.base import BaseModel
from envigraph.models.g2s_decoder import TransformerDecoderXL
from envigraph.models.g2s_encoder import AttnEncoderXL, GraphFeatEncoder
from envigraph.utils.format_data import get_canon_func, get_workers
from envigraph.utils.graph_features import (
    ATOM_FDIM,
    BOND_FDIM,
    G2SBatch,
    collate_graph_distances,
    collate_graph_features,
    encode_g2s_reactions,
    get_graph_features_from_smi,
)
from envigraph.utils.torch_extensions import (
    FuncLR,
    PositionalEncoding,
    beam_decode,
    decode_mol,
    process_seq_test_outputs,
    seq_metrics,
)


def _normalize_vocab(vocab: Any, tokenizer_name: str = "regex") -> tuple[dict[str, int], dict[int, str]]:
    """Accept (char_to_i, i_to_char), tokenizers_stereo.json dicts, or legacy vocab objects."""
    if isinstance(vocab, (tuple, list)):
        char_to_i, i_to_char = vocab
        i_to_char = {int(k): v for k, v in i_to_char.items()}
        return char_to_i, i_to_char
    if isinstance(vocab, dict):
        if tokenizer_name in vocab and isinstance(vocab[tokenizer_name], dict):
            char_to_i = vocab[tokenizer_name]
        elif "[nop]" in vocab:
            char_to_i = vocab
        else:
            raise KeyError(f"Tokenizer {tokenizer_name!r} not found in vocabulary dictionary")
        i_to_char = {int(i): c for c, i in char_to_i.items()}
        return char_to_i, i_to_char
    return vocab.vocabulary, vocab.decoder_vocabulary


class EnviGraphModel(BaseModel):
    """
    Biodegradation model with a Graph2SMILES-derived directed molecular graph encoder.

    Architecture:
    - Encoder: GraphFeatEncoder (D-GAT-GRU) + AttnEncoderXL (Relative Positional Encoding)
    - Decoder: TransformerDecoderXL with sequence-relative self-attention
      (canonical configs use decoder_rel_pos_buckets=4).
    """

    graph_batch_kind = "g2s"

    def __init__(self, config: dict, vocab: Any, p_args, **kwargs):
        super().__init__(p_args)
        # Save hyperparameters for logging (excludes vocab as it's too large)
        self.save_hyperparameters(ignore=["vocab"])

        tokenizer_name = getattr(self.args, "tokenizer", "regex")
        self.char_to_i, self.i_to_char = _normalize_vocab(vocab, tokenizer_name=tokenizer_name)

        self.save_path = str(
            getattr(self.args, "output_dir", None)
            or f"results/{getattr(self.args, 'model_name', 'enviGraph')}/"
            f"{getattr(self.args, 'data_name', 'default')}_{getattr(self.args, 'preprocessor', 'rdkit')}"
        )
        os.makedirs(self.save_path, exist_ok=True)

        self.pad_id = self.char_to_i["[nop]"]
        self.d_model = config["d_model"]
        n_heads = config["n_heads"]
        d_feedforward = config["d_feedforward"]
        dropout = config["dropout"]
        n_layers = config["n_layers"]
        smoothing = config["smoothing"]
        self.warm_up_steps = config["warm_up"]
        self.canon_func = get_canon_func(p_args)
        self.max_len = (
            getattr(self.args, "max_len", 256) + 20 if "max_len" not in kwargs else kwargs["max_len"]
        )
        self.model_config = config
        self.pretrained_step_offset = config.get("pretrained_step_offset", 0)

        # Encoder config
        encoder_hidden_size = config.get("encoder_hidden_size", self.d_model)
        encoder_num_layers = config.get("encoder_num_layers", 3)
        encoder_attn_heads = config.get("encoder_attn_heads", n_heads)
        attn_enc_num_layers = config.get("attn_enc_num_layers", 2)
        attn_enc_hidden_size = config.get("attn_enc_hidden_size", self.d_model)
        attn_enc_heads = config.get("attn_enc_heads", n_heads)
        attn_enc_filter_size = config.get("attn_enc_filter_size", d_feedforward)
        rel_pos_buckets = config.get("rel_pos_buckets", 11)
        rel_pos_type = config.get("rel_pos_type", "emb_only")
        compute_graph_distance = config.get("compute_graph_distance", True)

        # Decoder relative positional encoding config
        decoder_rel_pos_buckets = config.get("decoder_rel_pos_buckets", 0)
        decoder_rel_pos_type = config.get("decoder_rel_pos_type", "emb_only")
        self.use_decoder_rel_pos = decoder_rel_pos_buckets > 0

        # Metrics and outputs
        self.model_outputs = {"train": [], "val": [], "test": []}
        self.metric_history = {
            "loss": {"train": [], "val": []},
            "char_acc": {"train": [], "val": []},
            "seq_acc": {"train": [], "val": []},
        }
        self.final_test_metrics = {}
        self.train_steps = None
        self.compute_graph_distance = compute_graph_distance

        # D-GAT Encoder
        self.encoder = GraphFeatEncoder(
            n_atom_feat=sum(ATOM_FDIM),
            n_bond_feat=BOND_FDIM,
            h_size=encoder_hidden_size,
            depth=encoder_num_layers,
            n_heads=encoder_attn_heads,
            dropout=dropout,
            attn_dropout=dropout,
        )

        # AttnEncoderXL (Relative Positional Encoding)
        if attn_enc_num_layers > 0:
            self.attention_encoder = AttnEncoderXL(
                num_layers=attn_enc_num_layers,
                d_model=attn_enc_hidden_size,
                heads=attn_enc_heads,
                d_ff=attn_enc_filter_size,
                dropout=dropout,
                attention_dropout=dropout,
                rel_pos_buckets=rel_pos_buckets,
                rel_pos_type=rel_pos_type,
            )
        else:
            self.attention_encoder = None

        # Bridge layer (if encoder/decoder dims differ)
        if encoder_hidden_size != self.d_model:
            self.bridge_layer = nn.Linear(encoder_hidden_size, self.d_model, bias=True)
        else:
            self.bridge_layer = None

        # Decoder
        self.embedding = nn.Embedding(len(self.char_to_i), self.d_model, padding_idx=self.pad_id)
        self.pos_embedding = PositionalEncoding(self.d_model, dropout=dropout, max_len=self.max_len)
        self.decoder_dropout = nn.Dropout(0.0)

        if self.use_decoder_rel_pos:
            self.decoder = TransformerDecoderXL(
                num_layers=n_layers,
                d_model=self.d_model,
                n_heads=n_heads,
                d_ff=d_feedforward,
                dropout=dropout,
                max_rel_pos=decoder_rel_pos_buckets,
                rel_pos_type=decoder_rel_pos_type,
            )
        else:
            dec_norm = nn.LayerNorm(self.d_model)
            decoder_layer = nn.TransformerDecoderLayer(
                self.d_model,
                n_heads,
                d_feedforward,
                dropout,
                batch_first=True,
                norm_first=True,
            )
            self.decoder = nn.TransformerDecoder(decoder_layer, n_layers, norm=dec_norm)

        self.linear = nn.Linear(self.d_model, len(self.char_to_i))
        self.loss_fn = nn.CrossEntropyLoss(ignore_index=self.pad_id, label_smoothing=smoothing)
        self.softmax = nn.LogSoftmax(dim=-1)

        self._init_params()

    def encode_and_reshape(self, reaction_batch: G2SBatch):
        """Encode graph and reshape for decoder."""
        hatom, _ = self.encoder(reaction_batch)

        if self.bridge_layer is not None:
            hatom = self.bridge_layer(hatom)

        atom_scope = reaction_batch.atom_scope
        memory_lengths = [scope[-1][0] + scope[-1][1] - scope[0][0] for scope in atom_scope]

        assert 1 + sum(memory_lengths) == hatom.size(0), (
            f"Memory lengths calculation error: {hatom.size(0)} vs {memory_lengths}"
        )

        memory_bank = torch.split(hatom, [1] + memory_lengths, dim=0)
        padded_memory_bank = []
        max_length = max(memory_lengths)

        for length, h in zip(memory_lengths, memory_bank[1:]):
            m = nn.ZeroPad2d((0, 0, 0, max_length - length))
            padded_memory_bank.append(m(h))

        padded_memory_bank = torch.stack(padded_memory_bank, dim=1)  # [max_t, b, h]
        memory_lengths = torch.tensor(memory_lengths, dtype=torch.long, device=padded_memory_bank.device)

        if self.attention_encoder is not None:
            if reaction_batch.distances is None:
                raise ValueError(
                    "Graph distances are required when attention_encoder is enabled. "
                    "Ensure compute_graph_distance=True in config (default)."
                )
            padded_memory_bank = self.attention_encoder(
                padded_memory_bank,
                memory_lengths,
                reaction_batch.distances,
            )

        enc_out = padded_memory_bank.transpose(0, 1)

        max_len = enc_out.size(1)
        src_mask = torch.arange(max_len, device=memory_lengths.device).unsqueeze(0) >= memory_lengths.unsqueeze(1)

        return enc_out, src_mask

    def embed(self, x: Tensor) -> Tensor:
        """Embed and add positional encoding."""
        x = self.embedding(x) * math.sqrt(self.d_model)
        return self.pos_embedding(x)

    def decode(self, trg: Tensor, enc_out: Tensor, src_mask: Tensor, test: bool = False) -> Tensor:
        """Decode target sequence."""
        trg_mask = torch.eq(trg, self.pad_id)
        trg = self.embed(trg)
        trg = self.decoder_dropout(trg)

        if self.use_decoder_rel_pos:
            dec_out = self.decoder(
                trg,
                enc_out,
                tgt_mask=None,
                tgt_key_padding_mask=trg_mask,
                memory_key_padding_mask=src_mask,
            )
        else:
            square_mask = nn.Transformer.generate_square_subsequent_mask(trg.size(1), device=trg.device)
            square_mask = torch.ne(square_mask, 0.0)
            dec_out = self.decoder(
                trg,
                enc_out,
                tgt_mask=square_mask,
                tgt_key_padding_mask=trg_mask,
                memory_key_padding_mask=src_mask,
            )

        output = self.linear(dec_out)
        if test:
            output = self.softmax(output)
        return output

    def forward(self, src: G2SBatch, trg: Tensor) -> Tensor:
        """Forward pass."""
        enc_out, src_mask = self.encode_and_reshape(src)
        output = self.decode(trg, enc_out, src_mask)
        return torch.transpose(output, 1, 2)

    def x_step(self, batch: tuple, step_type: str, save_output: bool = False) -> Tensor:
        """Training/validation step."""
        if len(batch) == 3:
            x, y, _src_tokens = batch
        else:
            x, y = batch
        y_in = y[:, :-1]
        y_out = y[:, 1:]

        model_out = self.forward(x, y_in)
        loss = self.loss_fn(model_out, y_out)

        seq_acc, char_acc = seq_metrics(model_out.detach().argmax(1), y_out, self.pad_id)

        batch_size = y.size(0)
        self.log(
            f"{step_type}_loss",
            loss.item(),
            on_step=step_type == "train",
            logger=True,
            sync_dist=True,
            prog_bar=True,
            batch_size=batch_size,
        )

        if step_type == "train":
            opt = self.trainer.optimizers[0]
            lr = opt.param_groups[0]["lr"]
            self.log("lr", lr, on_step=True, prog_bar=True, batch_size=1)

        is_training = step_type == "train"
        self.log(
            f"{step_type}_seq_acc",
            seq_acc,
            on_step=is_training,
            on_epoch=True,
            sync_dist=True,
            prog_bar=True,
            batch_size=batch_size,
        )
        self.log(
            f"{step_type}_char_acc",
            char_acc,
            on_step=is_training,
            on_epoch=True,
            sync_dist=True,
            prog_bar=True,
            batch_size=batch_size,
        )

        self.metric_history["loss"][step_type].append(loss.item())
        self.metric_history["char_acc"][step_type].append(char_acc.item())
        self.metric_history["seq_acc"][step_type].append(seq_acc.item())

        if save_output:
            self.model_outputs[step_type].append([model_out.detach().cpu(), y_out.cpu()])

        return loss

    def test_step(self, batch: tuple, batch_id: int) -> None:
        """Test step with beam decoding."""
        x, y, src_tokens = batch
        num_beams = 3 if getattr(self.args, "debug", False) else self.model_config.get("beam_size", 5)
        sorted_mols, sorted_lls, _sorted_all_lls = beam_decode(self, x, num_beams=num_beams)
        self.model_outputs["test"].append(
            (src_tokens.cpu(), [sorted_mols.cpu(), y.cpu(), sorted_lls.cpu()])
        )

    def on_test_epoch_end(self) -> None:
        outputs = self.model_outputs["test"]
        self.final_test_metrics.update(
            process_seq_test_outputs(
                outputs,
                os.path.abspath(self.trainer.logger.log_dir),
                self.i_to_char,
                self.args,
            )
        )

    def reset_model(self):
        """Reset model state for k-fold."""
        self.final_test_metrics = {}
        self.model_outputs = {"train": [], "val": [], "test": []}
        self.metric_history = {
            "loss": {"train": [], "val": []},
            "char_acc": {"train": [], "val": []},
            "seq_acc": {"train": [], "val": []},
        }
        self._init_params()

    def smiles_to_smiles_inf(self, smiles: list[str], **kwargs):
        """
        Inference interface: SMILES in, SMILES out.

        Args:
            smiles: List of input SMILES strings

        Returns:
            Tuple of (predicted_smiles, predicted_probabilities)
        """
        num_beams = kwargs.get("num_beams", self.model_config.get("beam_size", 5))
        tokenizer_type = getattr(self.args, "tokenizer", "regex")

        with torch.no_grad():
            self.eval()

            graph_features_list = []
            a_lengths = []
            bad_smiles = []

            for i, smi in enumerate(smiles):
                gf = get_graph_features_from_smi(smi)
                if gf is None:
                    bad_smiles.append(i)
                    print(f"Can't parse: {smi}")
                else:
                    (
                        a_scope,
                        _a_scope_len,
                        b_scope,
                        _b_scope_len,
                        a_features,
                        a_features_len,
                        b_features,
                        _b_features_len,
                        a_graph,
                        b_graph,
                    ) = gf
                    graph_features_list.append(
                        (a_scope, b_scope, a_features, b_features, a_graph, b_graph)
                    )
                    a_lengths.append(a_features_len)

            if len(graph_features_list) == 0:
                return [[""] for _ in smiles], [[float("-inf")] for _ in smiles]

            sorted_mols = []
            sorted_lls = []

            batch_size = max(1, getattr(self.args, "batch_size", 32) // 2)
            for batch_i in range(0, len(graph_features_list), batch_size):
                batch_gf = graph_features_list[batch_i : batch_i + batch_size]
                batch_a_lengths = a_lengths[batch_i : batch_i + batch_size]

                fnode, fmess, agraph, bgraph, atom_scope, bond_scope = collate_graph_features(
                    batch_gf, directed=True
                )

                dummy_tgt = torch.zeros(len(batch_gf), 1, dtype=torch.long)
                tgt_lengths = torch.ones(len(batch_gf), dtype=torch.long)

                distances = None
                if self.compute_graph_distance:
                    distances = collate_graph_distances(batch_gf, batch_a_lengths)

                g2s_batch = G2SBatch(
                    fnode=fnode,
                    fmess=fmess,
                    agraph=agraph,
                    bgraph=bgraph,
                    atom_scope=atom_scope,
                    bond_scope=bond_scope,
                    tgt_token_ids=dummy_tgt,
                    tgt_lengths=tgt_lengths,
                    distances=distances,
                )
                g2s_batch.to(self.device)

                sorted_mols_b, sorted_lls_b, _ = beam_decode(self, g2s_batch, num_beams=num_beams)
                sorted_mols.extend(sorted_mols_b)
                sorted_lls.extend(sorted_lls_b)

            sorted_mols = torch.stack(sorted_mols, dim=0).cpu().numpy()
            sorted_lls = torch.stack(sorted_lls, dim=0).cpu().numpy()

            predicted_smiles = []
            predicted_probabilities = []

            for i in range(len(sorted_mols)):
                pred_smiles = []
                pred_probas = []
                for j in range(len(sorted_mols[i])):
                    decoded = decode_mol(
                        sorted_mols[i, j], self.i_to_char, tokenizer_type, self.canon_func
                    )
                    if len(decoded) > 0:
                        pred_smiles.append(decoded)
                        pred_probas.append(sorted_lls[i, j].astype(float))
                predicted_smiles.append(pred_smiles)
                predicted_probabilities.append(pred_probas)

            for idx in sorted(bad_smiles, reverse=True):
                predicted_smiles.insert(idx, [""])
                predicted_probabilities.insert(idx, [float("-inf")])

            return predicted_smiles, predicted_probabilities

    def _transformer_lr(self, step):
        """Learning rate schedule with optional pretraining step offset for fine-tuning."""
        step += getattr(self, "pretrained_step_offset", 0)

        mult = self.d_model**-0.5
        step = 1 if step == 0 else step
        lr = min(step**-0.5, step * (self.warm_up_steps**-1.5))
        return self.model_config["lr"] * mult * lr

    def configure_optimizers(self):
        """Configure optimizer and scheduler."""
        optimiser = torch.optim.Adam(
            self.parameters(),
            lr=self.model_config["lr"],
            weight_decay=self.model_config["weight_decay"],
        )
        trans_sch = FuncLR(optimiser, lr_lambda=self._transformer_lr)
        sch = {"scheduler": trans_sch, "interval": "step"}
        return [optimiser], [sch]

    def encode_data(self, smiles: list, no_mapping_split: bool = False):
        """Encode SMILES data into G2SBatch DataLoaders for training."""
        split_path = os.path.join(self.save_path, "split.json")
        if os.path.exists(split_path):
            print(f"Loading cached splits from {split_path}")
            with open(split_path, encoding="utf-8") as split_file:
                splits = json.load(split_file)
            train = splits["train"]
            val = splits["val"]
            test = splits["test"]
        else:
            if no_mapping_split:
                train, temp = train_test_split(smiles, train_size=0.8, shuffle=True, random_state=1)
                val, test = train_test_split(temp, train_size=0.5, shuffle=True, random_state=1)
            else:
                reactants_set = set()
                reactants = []
                for r in smiles:
                    reactant = r.split(">>")[0]
                    if reactant not in reactants_set:
                        reactants_set.add(reactant)
                        reactants.append(reactant)

                train_r, temp_r = train_test_split(reactants, train_size=0.8, shuffle=True, random_state=1)
                val_r, test_r = train_test_split(temp_r, train_size=0.5, shuffle=True, random_state=1)

                train_r, val_r, test_r = set(train_r), set(val_r), set(test_r)
                train = [s for s in smiles if s.split(">>")[0] in train_r]
                val = [s for s in smiles if s.split(">>")[0] in val_r]
                test = [s for s in smiles if s.split(">>")[0] in test_r]

            with open(split_path, "w", encoding="utf-8") as split_file:
                json.dump({"train": train, "val": val, "test": test}, split_file)
            print(f"Saved splits to {split_path}")

        print(f"Train: {len(train)}, Val: {len(val)}, Test: {len(test)}")

        train_cache = os.path.join(self.save_path, "train_encoded.pt")
        val_cache = os.path.join(self.save_path, "val_encoded.pt")
        test_cache = os.path.join(self.save_path, "test_encoded.pt")

        train_data = encode_g2s_reactions(train, self.char_to_i, self.args, cache_path=train_cache)
        val_data = encode_g2s_reactions(val, self.char_to_i, self.args, cache_path=val_cache)
        test_data = encode_g2s_reactions(test, self.char_to_i, self.args, cache_path=test_cache)

        train_loader = self._create_loader_from_encoded(train_data, shuffle=True)
        val_loader = self._create_loader_from_encoded(val_data, shuffle=False)
        test_loader = self._create_loader_from_encoded(test_data, shuffle=False)

        return train_loader, val_loader, test_loader

    def encode_data_kfold(self, smiles: list, extras: list = None):
        """Encode data for k-fold cross validation."""
        reactants_set = set()
        reactants = []
        for r in smiles:
            reactant = r.split(">>")[0]
            if reactant not in reactants_set:
                reactants_set.add(reactant)
                reactants.append(reactant)

        kf = KFold(n_splits=5, shuffle=True, random_state=1)
        folds = []

        for train_idx, test_idx in kf.split(reactants):
            train_r = {reactants[i] for i in train_idx}
            test_r = {reactants[i] for i in test_idx}

            train = [s for s in smiles if s.split(">>")[0] in train_r]
            test = [s for s in smiles if s.split(">>")[0] in test_r]

            if extras:
                train.extend(extras)

            train_reactants = list({s.split(">>")[0] for s in train})
            train_r2, val_r2 = train_test_split(train_reactants, train_size=0.9, random_state=1)
            train_r2, val_r2 = set(train_r2), set(val_r2)

            train_final = [s for s in train if s.split(">>")[0] in train_r2]
            val_final = [s for s in train if s.split(">>")[0] in val_r2]

            train_loader = self._encode_and_create_loader(train_final, shuffle=True)
            val_loader = self._encode_and_create_loader(val_final, shuffle=False)
            test_loader = self._encode_and_create_loader(test, shuffle=False)

            folds.append((train_loader, val_loader, test_loader))

        return folds

    def _encode_and_create_loader(self, smiles: list, shuffle: bool = True, cache_path: str = None):
        encoded_data = encode_g2s_reactions(smiles, self.char_to_i, self.args, cache_path=cache_path)
        return self._create_loader_from_encoded(encoded_data, shuffle=shuffle)

    def _create_loader_from_encoded(self, encoded_data: list, shuffle: bool = True):
        if len(encoded_data) == 0:
            raise ValueError("No valid encoded data")

        batch_type = self.model_config.get("batch_type", "samples")
        batch_size = self.model_config.get("batch_size", 64)

        dataset = G2SDataset(
            encoded_data,
            self.char_to_i,
            self.compute_graph_distance,
            batch_type=batch_type,
            batch_size=batch_size,
        )

        if batch_type == "tokens":
            dataset.prepare_batches(shuffle_in_bucket=shuffle)
            loader = DataLoader(
                dataset,
                batch_size=1,
                shuffle=False,
                num_workers=get_workers(getattr(self.args, "debug", False)),
                collate_fn=dataset.collate_fn,
                pin_memory=torch.cuda.is_available(),
            )
        else:
            loader = DataLoader(
                dataset,
                batch_size=batch_size,
                shuffle=shuffle,
                num_workers=get_workers(getattr(self.args, "debug", False)),
                collate_fn=dataset.collate_fn,
                pin_memory=torch.cuda.is_available(),
                persistent_workers=False,
            )

        return loader


class G2SDataset:
    """Dataset for EnviGraphModel with pre-tokenized data.

    Supports both fixed sample batching ("samples") and dynamic token-budget
    batching ("tokens").
    """

    def __init__(
        self,
        data: list,
        char_to_i: dict,
        compute_distance: bool = True,
        batch_type: str = "samples",
        batch_size: int = 64,
    ):
        self.data = data
        self.char_to_i = char_to_i
        self.compute_distance = compute_distance
        self.batch_type = batch_type
        self.batch_size = batch_size
        self.batch_indices = None
        self._use_prebatching = batch_type == "tokens"

    def prepare_batches(self, shuffle_in_bucket: bool = True, bucket_size: int = 1000):
        if self.batch_type == "tokens":
            src_lengths = np.array([len(d[1]) for d in self.data])
            sorted_indices = np.argsort(src_lengths)

            if shuffle_in_bucket:
                for i in range(0, len(sorted_indices), bucket_size):
                    np.random.shuffle(sorted_indices[i : i + bucket_size])

            self.data = [self.data[i] for i in sorted_indices]
            src_lengths = src_lengths[sorted_indices]
            self.batch_indices = self._compute_token_batches(src_lengths)
        else:
            n = len(self.data)
            self.batch_indices = [(i, min(i + self.batch_size, n)) for i in range(0, n, self.batch_size)]

    def _compute_token_batches(self, src_lengths):
        batches = []
        start = 0
        max_len = 0

        for i in range(len(src_lengths)):
            src_len = src_lengths[i]
            new_max_len = max(max_len, src_len)
            num_samples = i - start + 1

            if new_max_len * num_samples > self.batch_size and i > start:
                batches.append((start, i))
                start = i
                max_len = src_len
            else:
                max_len = new_max_len

        if start < len(src_lengths):
            batches.append((start, len(src_lengths)))

        return batches

    def __len__(self):
        if self._use_prebatching and self.batch_indices is not None:
            return len(self.batch_indices)
        return len(self.data)

    def __getitem__(self, idx):
        if self._use_prebatching and self.batch_indices is not None:
            start, end = self.batch_indices[idx]
            batch_items = []
            for i in range(start, end):
                graph_features, src_tokens, tgt_tokens, a_length = self.data[i]
                batch_items.append(
                    {
                        "graph_features": graph_features,
                        "a_length": a_length,
                        "product_tokens": tgt_tokens,
                        "src_tokens": src_tokens,
                    }
                )
            return batch_items

        graph_features, src_tokens, tgt_tokens, a_length = self.data[idx]
        return {
            "graph_features": graph_features,
            "a_length": a_length,
            "product_tokens": tgt_tokens,
            "src_tokens": src_tokens,
        }

    def collate_fn(self, batch):
        """Custom collate function to create G2SBatch."""
        if self._use_prebatching and self.batch_indices is not None:
            batch = batch[0]

        graph_features_list = [item["graph_features"] for item in batch]
        a_lengths = [item["a_length"] for item in batch]
        product_tokens = [item["product_tokens"].clone().detach().to(dtype=torch.long) for item in batch]
        src_tokens = [item["src_tokens"].clone().detach().to(dtype=torch.long) for item in batch]

        fnode, fmess, agraph, bgraph, atom_scope, bond_scope = collate_graph_features(
            graph_features_list, directed=True
        )

        tgt_token_ids = torch.nn.utils.rnn.pad_sequence(
            product_tokens, batch_first=True, padding_value=self.char_to_i["[nop]"]
        )
        tgt_lengths = torch.tensor([len(t) for t in product_tokens], dtype=torch.long)

        src_token_ids = torch.nn.utils.rnn.pad_sequence(
            src_tokens, batch_first=True, padding_value=self.char_to_i["[nop]"]
        )

        distances = None
        if self.compute_distance:
            distances = collate_graph_distances(graph_features_list, a_lengths)

        g2s_batch = G2SBatch(
            fnode=fnode,
            fmess=fmess,
            agraph=agraph,
            bgraph=bgraph,
            atom_scope=atom_scope,
            bond_scope=bond_scope,
            tgt_token_ids=tgt_token_ids,
            tgt_lengths=tgt_lengths,
            distances=distances,
        )

        return g2s_batch, tgt_token_ids, src_token_ids


# Backward-compatibility aliases for historical checkpoints and imports
EnviGraphFormerModel = EnviGraphModel
Graph2SMILESOriginal = EnviGraphModel
