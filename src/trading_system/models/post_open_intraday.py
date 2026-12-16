"""Thin adapters over the existing two-layer GRU and one-layer GCN."""
import numpy as np
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence,pad_packed_sequence,PackedSequence

from trading_system.models.neural.gru_base import build_gru_module
from trading_system.models.neural.config import GRUConfig
from trading_system.models.specs import ModelBuildContext
from trading_system.models.multimodal_branches import GNNBranch


def tensor(value,module):
    return torch.as_tensor(np.asarray(value).copy(),dtype=torch.float32,device=next(module.parameters()).device)


class OpenGRU(nn.Module):
    def __init__(self,width,config):
        super().__init__()
        settings = GRUConfig(hidden_size=config.hidden_size,num_layers=config.gru_layers,
            dropout=config.dropout,temporal_pooling="attention",head_type="linear")
        self.encoder = build_gru_module(ModelBuildContext(input_size=width,context_len=1),settings,torch,nn,
            head_factory=lambda hidden,classes: nn.Linear(hidden+1,classes))
        # cuDNN's internal multi-layer dropout has an opaque RNG state that
        # torch.manual_seed cannot reliably replay between the two financial
        # passes. Use the same GRU weights in one-layer cuDNN modules and an
        # explicit, seed-replayable dropout BETWEEN layers (same architecture).
        original = self.encoder.recurrent
        layers = []
        for index in range(config.gru_layers):
            layer = nn.GRU(width if index==0 else config.hidden_size,config.hidden_size,batch_first=True)
            with torch.no_grad():
                for stem in ("weight_ih","weight_hh","bias_ih","bias_hh"):
                    getattr(layer,stem+"_l0").copy_(getattr(original,stem+f"_l{index}"))
            layers.append(layer)
        self.recurrent_layers = nn.ModuleList(layers)
        self.inter_layer_dropout = config.dropout
        del self.encoder.recurrent
        self.embedding_size = config.hidden_size+1

    def encode(self,batch):
        values = tensor(batch["sequence"],self)
        lengths = torch.as_tensor(batch["lengths"],dtype=torch.long,device="cpu")
        packed = pack_padded_sequence(values,lengths,batch_first=True,enforce_sorted=False)
        outputs = packed
        for i,layer in enumerate(self.recurrent_layers):
            outputs,_ = layer(outputs)
            if i+1<len(self.recurrent_layers):
                dropped = torch.nn.functional.dropout(outputs.data,self.inter_layer_dropout,training=self.training)
                outputs = PackedSequence(dropped,outputs.batch_sizes,outputs.sorted_indices,outputs.unsorted_indices)
        outputs,_ = pad_packed_sequence(outputs,batch_first=True,total_length=values.shape[1])
        scores = self.encoder.attention_score(torch.tanh(self.encoder.attention_projection(outputs))).squeeze(-1)
        valid = torch.arange(values.shape[1],device=values.device)[None,:]<lengths.to(values.device)[:,None]
        weights = torch.softmax(scores.masked_fill(~valid,-torch.inf),dim=1)
        pooled = (outputs*weights[:,:,None]).sum(dim=1)
        return torch.cat([pooled,tensor(batch["open_gap"],self)],dim=1)

    def forward(self,batch):
        return self.encoder.head(self.encode(batch))


class OpenGCN(nn.Module):
    def __init__(self,width,config):
        super().__init__()
        self.branch = GNNBranch(width,hidden_size=config.hidden_size,num_layers=1,dropout=0.,graph_mode="provided")
        self.embedding_size = config.hidden_size

    def encode(self,batch):
        hidden = torch.relu(self.branch.input_projection(tensor(batch["node"],self)))
        adjacency = tensor(batch["adjacency"],self)
        for layer in self.branch.convolutions:
            hidden = self.branch.dropout(torch.relu(layer(adjacency@hidden)))
        return hidden

    def forward(self,batch):
        return self.branch.head(self.encode(batch))


class FrozenRepresentationHead(nn.Module):
    def __init__(self,width):
        super().__init__()
        self.head = nn.Linear(width,3)
        self.register_buffer("mean",torch.zeros(width))
        self.register_buffer("scale",torch.ones(width))
        self.embedding_size = width

    def set_normalization(self,training):
        x = torch.as_tensor(np.asarray(training).copy(),dtype=torch.float32,device=self.mean.device)
        self.mean.copy_(x.mean(dim=0))
        self.scale.copy_(x.std(dim=0,unbiased=False).clamp_min(1e-6))

    def encode(self,batch):
        return ((tensor(batch["embedding"],self)-self.mean)/self.scale).clamp(-12,12)

    def forward(self,batch):
        return self.head(self.encode(batch))


def build_model(name,width,config):
    if name == "gru":
        return OpenGRU(width-1,config)
    if name == "gnn":
        return OpenGCN(width,config)
    if name == "fusion":
        return FrozenRepresentationHead(2*config.hidden_size+1)
    raise ValueError("Unknown model")
