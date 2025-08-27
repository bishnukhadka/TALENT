import torch
import torch.nn as nn
import torch.nn.functional as F
from TALENT.model.lib.mambular.arch import MLPhead
from TALENT.model.lib.mambular.mamba_arch import Mamba
from typing import Optional
from dataclasses import field
from collections.abc import Callable
from ..lib.mambular.embedding_layer import EmbeddingLayer

# added from https://github.com/OpenTabular/DeepTabular/blob/master/mambular/base_models/mambular.py
class Mambular(nn.Module):
    """A Mambular model for tabular data, integrating feature embeddings, Mamba transformations, and a configurable
    architecture for processing categorical and numerical features with pooling and normalization.

    Parameters
    ----------
    cat_feature_info : dict
        Dictionary containing information about categorical features, including their names and dimensions.
    num_feature_info : dict
        Dictionary containing information about numerical features, including their names and dimensions.
    num_classes : int, optional
        The number of output classes or target dimensions for regression, by default 1.
    config : DefaultMambularConfig, optional
        Configuration object with model hyperparameters such as dropout rates, head layer sizes, Mamba version, and
        other architectural configurations, by default DefaultMambularConfig().
    **kwargs : dict
        Additional keyword arguments for the BaseModel class.

    Attributes
    ----------
    pooling_method : str
        Pooling method to aggregate features after the Mamba layer.
    shuffle_embeddings : bool
        Flag indicating if embeddings should be shuffled, as specified in the configuration.
    embedding_layer : EmbeddingLayer
        Layer for embedding categorical and numerical features.
    mamba : Mamba or MambaOriginal
        Mamba-based transformation layer based on the version specified in config.
    norm_f : nn.Module
        Normalization layer for the processed features.
    tabular_head : MLP
        MLP layer to produce the final prediction based on the output of the Mamba layer.
    perm : torch.Tensor, optional
        Permutation tensor used for shuffling embeddings, if enabled.

    Methods
    -------
    forward(num_features, cat_features)
        Perform a forward pass through the model, including embedding, Mamba transformation, pooling,
        and prediction steps.
    """

    def __init__(
        self,
        *,
        categories_list: Optional[list[int]] = None,
        num_classes: int = 1, 
        n_num_features: Optional[int] = None,
        # Architecture Parameters
        d_model: int = 64,
        n_layers: int = 4,
        d_conv: int = 4,
        dilation: int = 1,
        expand_factor: int = 2,
        bias: bool = False,
        dropout: float = 0.0,
        dt_rank: str = "auto",
        d_state: int = 128,
        dt_scale: float = 1.0,
        dt_init: str = "random",
        dt_max: float = 0.1,
        dt_min: float = 1e-04,
        dt_init_floor: float = 1e-04,
        norm: str = "RMSNorm",
        activation: Callable = nn.SiLU(),  # noqa: RUF009
        conv_bias: bool = False,
        AD_weight_decay: bool = True,
        BC_layer_norm: bool = False,
        layer_norm_eps: float = 1e-05,

        # Embedding Parameters
        shuffle_embeddings: bool = False,

        # Head Parameters
        head_layer_sizes: list = field(default_factory=list),
        head_dropout: float = 0.5,
        head_skip_layers: bool = False,
        head_activation: Callable = nn.SELU(),  # noqa: RUF009
        head_use_batch_norm: bool = False,

        # Additional Features
        pooling_method: str = "avg",
        bidirectional: bool = False,
        use_learnable_interaction: bool = False,
        use_cls: bool = False,
        use_pscan: bool = False,

        # Mamba Version
        # mamba_version: str = "mamba1"
        mamba_version: str = "mamba-torch",
        dim_feedforward : int=256, 
        
        # embedding parameters
        use_embeddings: bool = False,
        embedding_activation: Callable = nn.Identity(),  # noqa: RUF009
        embedding_type: str = "linear",
        embedding_bias: bool = False,
        layer_norm_after_embedding: bool = False,
        plr_lite: bool = False,
        n_frequencies: int = 48,
        frequencies_init_scale: float = 0.01,
        embedding_projection: bool = True,
        embedding_dropout: float = 0.0,
        cls_position : int = 0,
        **kwargs
    ):
        super().__init__()
        self.categories_list = categories_list
        self.n_num_features = n_num_features
        self.d_model = d_model
        self.n_layers = n_layers
        self.d_conv = d_conv
        self.dilation = dilation
        self.expand_factor = expand_factor
        self.bias = bias
        self.dropout = dropout
        self.dt_rank = dt_rank
        self.d_state = d_state
        self.dt_scale = dt_scale
        self.dt_init = dt_init
        self.dt_max = dt_max
        self.dt_min = dt_min
        self.dt_init_floor = dt_init_floor
        self.norm = norm
        self.activation = get_activation(activation)  # noqa: RUF009
        self.conv_bias = conv_bias
        self.AD_weight_decay = AD_weight_decay
        self.BC_layer_norm = BC_layer_norm
        self.shuffle_embeddings = shuffle_embeddings
        self.head_layer_sizes = head_layer_sizes
        self.head_dropout = head_dropout
        self.head_skip_layers = head_skip_layers
        self.head_activation = head_activation  # noqa: RUF009
        self.head_use_batch_norm = head_use_batch_norm
        self.pooling_method = pooling_method
        self.bidirectional = bidirectional
        self.use_learnable_interaction = use_learnable_interaction
        self.use_cls = use_cls
        self.use_pscan = use_pscan
        self.mamba_version = mamba_version
        self.dim_feedforward= dim_feedforward
        self.use_embeddings = use_embeddings
        self.embedding_activation = embedding_activation  # noqa: RUF009
        self.embedding_type = embedding_type
        self.embedding_bias = embedding_bias 
        self.layer_norm_after_embedding = layer_norm_after_embedding
        self.plr_lite = plr_lite
        self.n_frequencies = n_frequencies,
        self.frequencies_init_scale= frequencies_init_scale
        self.embedding_projection=embedding_projection
        self.layer_norm_eps = layer_norm_eps
        self.embedding_dropout = embedding_dropout
        self.cls_position = cls_position

        print(f'self.mamba-version: {self.mamba_version}') 

        # embedding layer
        self.embedding_layer = EmbeddingLayer(
            categories_list=self.categories_list,
            n_num_features=self.n_num_features,
            d_model=self.d_model,
            layer_norm_after_embedding=self.layer_norm_after_embedding, 
            embedding_projection=self.embedding_projection, 
            use_cls=self.use_cls, 
            cls_position=0,
            embedding_dropout=self.embedding_dropout,
            embedding_type=self.embedding_type, 
            embedding_bias=self.embedding_bias, 
            n_frequencies=self.n_frequencies, 
            frequency_init_scale=self.frequencies_init_scale, 
            plr_lite=self.plr_lite, 
        )

        assert self.mamba_version == "mamba-torch", f"Expected mamba_version to be 'mamba-torch', but got '{self.mamba_version}'"
        if self.mamba_version == "mamba-torch":
            self.mamba = Mamba(
                    d_model=self.d_model,
                    expand_factor=self.expand_factor,
                    bias=self.bias,
                    d_conv=self.d_conv,
                    conv_bias=self.conv_bias,
                    dropout=self.dropout, 
                    dt_rank=self.dt_rank, 
                    d_state=self.d_state, 
                    dt_scale=self.dt_scale,
                    dt_init=self.dt_init, 
                    dt_max=self.dt_max, 
                    dt_min=self.dt_min, 
                    dt_init_floor=self.dt_init_floor, 
                    norm=self.norm,
                    layer_norm_eps=self.layer_norm_eps,
                    activation=self.activation, 
                    bidirectional=self.bidirectional, 
                    use_learnable_interaction=self.use_learnable_interaction, 
                    AD_weight_decay=self.AD_weight_decay, 
                    BC_layer_norm=self.BC_layer_norm, 
                    use_pscan=self.use_pscan, 
                    dilation=self.dilation,
                    n_layers=self.n_layers
            )
        # else:
        #     self.mamba = MambaOriginal(config)

        self.tabular_head = MLPhead(
            input_dim=self.d_model,
            head_layer_sizes=self.head_layer_sizes,
            head_dropout=self.head_dropout,
            head_skip_layers=self.head_skip_layers,
            head_activation=self.head_activation,  # noqa: RUF009
            head_use_batch_norm=self.head_use_batch_norm,
            output_dim=num_classes,
        )

        if self.shuffle_embeddings:
            self.perm = torch.randperm(self.embedding_layer.seq_len)

        # pooling
        n_inputs =len(self.categories_list) + self.n_num_features
        """
        Here, n_inputs = number of features given, 
        feature_information is (num_feature_info, cat_features_info, embedding_feature_info)
        that is returned from preprocessor.get_feature_info()
        
        We have self.n_num_features, self.n_cat_features but we do not have 
        embedding_feature_info in LAMDA-TALENT. 
        """
        self.initialize_pooling_layers(n_inputs=n_inputs)

    def initialize_pooling_layers(self, n_inputs):
        """Initializes the layers needed for learnable pooling methods based on self.pooling_method."""
        if self.pooling_method == "learned_flatten":
            # Flattening + Linear layer
            self.learned_flatten_pooling = nn.Linear(
                n_inputs * self.dim_feedforward, self.dim_feedforward
            )

        elif self.pooling_method == "attention":
            # Attention-based pooling with learnable attention weights
            self.attention_weights = nn.Parameter(torch.randn(self.dim_feedforward))

        elif self.pooling_method == "gated":
            # Gated pooling with a learned gating layer
            self.gate_layer = nn.Linear(self.dim_feedforward, self.dim_feedforward)

        elif self.pooling_method == "rnn":
            # RNN-based pooling: Use a small RNN (e.g., LSTM)
            self.pooling_rnn = nn.LSTM(
                input_size=self.dim_feedforward,
                hidden_size=self.dim_feedforward,
                num_layers=1,
                batch_first=True,
                bidirectional=False,
            )

        elif self.pooling_method == "conv":
            # Conv1D-based pooling with global max pooling
            self.conv1d_pooling = nn.Conv1d(
                in_channels=self.dim_feedforward,
                out_channels=self.dim_feedforward,
                kernel_size=3,  # or a configurable kernel size
                padding=1,  # ensures output has the same sequence length
            )
        
    def pool_sequence(self, out):
        """Pools the sequence dimension based on self.pooling_method."""

        if self.pooling_method == "avg":
            # Shape: (batch_size, ensemble_size, hidden_size) or (batch_size, hidden_size)
            return out.mean(dim=1)
        elif self.pooling_method == "max":
            return out.max(dim=1)[0]
        elif self.pooling_method == "sum":
            return out.sum(dim=1)
        elif self.pooling_method == "last":
            return out[:, -1, :]
        elif self.pooling_method == "cls":
            return out[:, 0, :]
        elif self.pooling_method == "learned_flatten":
            # Flatten sequence and apply a learned linear layer
            batch_size, seq_len, hidden_size = out.shape
            # Shape: (batch_size, seq_len * hidden_size)
            out = out.reshape(batch_size, -1)
            # Shape: (batch_size, hidden_size)
            return self.learned_flatten_pooling(out)
        elif self.pooling_method == "attention":
            # Attention-based pooling
            # Shape: (batch_size, seq_len)
            attention_scores = torch.einsum("bsh,h->bs", out, self.attention_weights)
            # Shape: (batch_size, seq_len, 1)
            attention_weights = torch.softmax(attention_scores, dim=1).unsqueeze(-1)
            out = (out * attention_weights).sum(
                dim=1
            )  # Weighted sum across the sequence, Shape: (batch_size, hidden_size)
            return out
        elif self.pooling_method == "gated":
            # Gated pooling
            # Shape: (batch_size, seq_len, hidden_size)
            gates = torch.sigmoid(self.gate_layer(out))
            out = (out * gates).sum(dim=1)  # Shape: (batch_size, hidden_size)
            return out
        else:
            raise ValueError(f"Invalid pooling method: {self.pooling_method}")

    def forward(
            self, 
            x_num, 
            x_cat,
            # x_embeddings # this need to be throughly understood before implementing. 
            ):
        """Defines the forward pass of the model.

        Parameters
        ----------
        data : tuple
            Input tuple of tensors of num_features, cat_features, embeddings.

        Returns
        -------
        Tensor
            The output predictions of the model.
        """

        x = self.embedding_layer(
            x_num, 
            x_cat
        )

        if self.shuffle_embeddings:
            x = x[:, self.perm, :]

        x = self.mamba(x)

        x = self.pool_sequence(x)

        preds = self.tabular_head(x)

        return preds
    

def get_activation(act_name):
    act_name = act_name.lower()
    if act_name == 'relu':
        return nn.ReLU()
    elif act_name == 'silu':
        return nn.SiLU()
    elif act_name == 'identity':
        return nn.Identity()
    elif act_name == 'gelu':
        return nn.GELU()
    elif act_name == 'selu':
        return nn.SELU()
    else:
        raise ValueError(f"Unsupported activation: {act_name}")