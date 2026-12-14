"""
Implements the SynNet architecture for temporal signal processing

The SynNet architecture is described in Bos & Muir 2022 [https://arxiv.org/abs/2208.12991] and Bos & Muir 2024 [https://arxiv.org/abs/2406.15112]
"""

from rockpool.nn.modules import TorchModule
from rockpool.nn.modules import LinearTorchQAT, LIFTorchQAT, TimeStepDropout, LIFExodus
from rockpool.parameters import Constant
from rockpool.nn.modules.torch.lif_torch import tau_to_bitshift, bitshift_to_tau
from rockpool.nn.modules.torch.lif_torch import PeriodicExponential
from rockpool.nn.combinators.sequential import TorchSequential

import torch

from copy import copy

from typing import List, Type, Union, Optional, Dict

import pdb

THRESHOLD_OUT = 2**15 - 1

__all__ = ["SynNetQAT"]


class SynNetQAT(TorchModule):
    """
    Define a ``SynNet`` architecture network

    This class wraps a ``SynNet`` network, as defined in [1, 2].
    This is a feedforward spiking network architecture, with a range of synaptic time constants in each layer.
    By default the time constants are constant (not trainable). This is modifiable with the ``train_time_constants`` argument.

    [1] Bos & Muir 2022. "Sub-mW Neuromorphic SNN audio processing applications with Rockpool and Xylo." ESSCIRC2022. https://arxiv.org/abs/2208.12991

    [2] Bos & Muir 2024. "Micro-power spoken keyword spotting on Xylo Audio 2." arXiv. https://arxiv.org/abs/2406.15112
    """

    def __init__(
        self,
        n_classes: int,
        n_channels: int,
        size_hidden_layers: List = [60],
        time_constants_per_layer: List = [10],
        tau_syn_base: float = 2e-3,
        tau_mem: float = 2e-3,
        tau_syn_out: float = 2e-3,
        quantize_time_constants: bool = True,
        train_time_constants: bool = False,
        threshold: float = 1.0,
        threshold_out: Union[float, List[float]] = None,
        train_threshold: bool = False,
        neuron_model: Type = LIFTorchQAT,
        max_spikes_per_dt: int = 31,
        max_spikes_per_dt_out: int = 1,
        p_dropout: float = 0.0,
        dt: float = 1e-3,
        output: str = "spikes",
        neuron_kwargs: Optional[Dict] = None,
        *args,
        **kwargs,
    ):
        """
        Define a ``SynNet`` architecture network

        Args:
            n_classes (int):                 number of output classes
            n_channels (int):                number of input channels
            size_hidden_layers (List[int]):       list of number of neurons per layer, list has length ``number_of_layers``. Default: ``[60]``
            time_constants_per_layer (List[float]): list of number of time synaptic constants per layer, list has length ``number_of_layers``. Default: ``[10]``
            tau_syn_base (float):            smallest synaptic time constants of hidden neurons in seconds. Default: 2ms, ``2e-3``
            tau_syn_out (float):             synaptic time constants of output neurons in seconds. Default: 2ms, ``2e-3``
            tau_mem (float):                 membrane time constant of all neurons in seconds. Default: 2ms, ``2e-3``
            quantize_time_constants (bool):  If ``True``, initial time constants will be rounded to values compatibe with Xylo deployment. Default: ``True``
            train_time_constants (bool): If ``True``, time constants will be trainable. Default: ``False``, do not train time constants
            threshold (float):               threshold of hidden neurons. Default: ``1.0``
            threshold_out (Union[List[float], float]):   thresholds of readout neurons, can only be set if output is spikes. Default: ``None``, use the same value as ``threshold``
            train_threshold (bool):          If ``True``, the threshold will be trainable. If ``False``, the threshold will be constant. Default: ``False``.
            neuron_model (Type):      neuron model used for all neurons. Default: :py:class:`LIFTorch`
            max_spikes_per_dt (int):             maximum number of spikes per time step of all neurons apart from output neurons. Default: ``31``
            max_spikes_per_dt_out (int):         maximum number of spikes per time step of output neurons. Default: ``1``
            p_dropout (float):               probability that each time step from each neuron is dropped during training. Default: ``0.0``
            dt (float):                      time step for simulation in seconds. Currently the values of the time step and the time constants are not independent, thus it should be chosen carefully to allow for interpretable time constants. Default: 1ms, ``1e-3``
            output (str):                    specification of output variable, one of ``['spikes', 'vmem']``. Default: ``spikes``
            neuron_kwargs (Optional[Dict]): If supplied, keyword arguments from this dictionary will be passed to ``neuron_model`` on instantiation. Default: If :py:class:`LIFTorch` or :py:class:`LIFExodus` are used, the arguments will be ``{'spike_generation_fn':PeriodicExponential, 'max_spikes_per_dt': max_spikes_per_dt_out}``
        """

        # - Initialise superclass
        super().__init__(
            shape=(n_channels, n_classes),
            spiking_input=True,
            spiking_output=output == "spikes",
            *args,
            **kwargs,
        )

        # The quantization-aware-training state lives in buffers, not plain
        # attributes, so that it is part of state_dict() and comes back with
        # load_state_dict(). As plain attributes it was silently dropped: a
        # network rebuilt from its constructor and loaded from a checkpoint
        # came back with QAT switched off and evaluated its floating-point
        # weights instead of the int8 grid they were trained onto. That runs
        # without error and gives plausible, wrong numbers.
        #
        # The properties below keep the old interface -- callers still assign
        # plain floats and bools -- because a buffer refuses a non-tensor
        # assignment, and the training loop sets qat_alpha every epoch.
        # forward() pushes these values to the linear and neuron modules on
        # each call, so only this top level needs to persist anything.
        #
        # They are registered with torch directly, bypassing
        # TorchModule.register_buffer. That override turns every persistent
        # buffer into a Rockpool State, and reset_state() returns every State
        # to its initial value -- so through the override, each reset_state()
        # call would quietly switch QAT back off, which every evaluation
        # makes. Registered this way torch keeps them in state_dict and moves
        # them with .to(), and Rockpool's state registry never sees them.
        for name, value in (("_qat_alpha", torch.tensor(0.0)),
                            ("_qat_enabled", torch.tensor(False)),
                            ("_qat_quantize_decay", torch.tensor(False)),
                            ("_qat_chip_dynamics", torch.tensor(False))):
            torch.nn.Module.register_buffer(self, name, value, persistent=True)

        # Set by load_state_dict: False when the checkpoint predates these
        # buffers and the QAT state above was left at its defaults.
        self.qat_state_restored = True

        if len(size_hidden_layers) != len(time_constants_per_layer):
            raise ValueError(
                "lists for hidden layer sizes and number of time constants per layer need to have the same length"
            )
        if tau_syn_base <= dt:
            raise ValueError(
                "the base synaptic time constant tau_syn_base needs to be larger than the time step dt"
            )

        if output not in ["spikes", "vmem"]:
            raise ValueError("output variable ", output, " not defined")
        if output == "vmem" and threshold_out is not None:
            raise ValueError(
                "threshold of readout neurons is not applied if output is vmem (membrane potential)"
            )

        # - Select the output threshold
        if output == "vmem":
            threshold_out = THRESHOLD_OUT
        else:
            threshold_out = threshold_out if threshold_out is not None else threshold

        self.output: str = output
        """ str: The output generated by this network. One of ``['spike', 'vmem']`` """

        self.dt: float = dt
        """ float: The time constant used by this network on initialisation """

        # round time constants to the values they will take when deploying to Xylo
        if quantize_time_constants:
            tau_mem_bitshift = torch.round(
                tau_to_bitshift(dt, torch.tensor(tau_mem))[0]
            ).int()
            tau_mem = bitshift_to_tau(dt, tau_mem_bitshift)[0].item()
            tau_syn_out_bitshift = torch.round(
                tau_to_bitshift(dt, torch.tensor(tau_syn_out))[0]
            ).int()
            tau_syn_out = bitshift_to_tau(dt, tau_syn_out_bitshift)[0].item()

        # - Make ``tau_mem`` constant, if it should not be trainable
        tau_mem = tau_mem if train_time_constants else Constant(tau_mem)

        # calculate how often time constants are repeated within a layer
        tau_repetitions = []
        for i, (n_hidden, n_tau) in enumerate(
            zip(size_hidden_layers, time_constants_per_layer)
        ):
            tau_repetitions.append(int(n_hidden / n_tau) + min(1, n_hidden % n_tau))

        # - Define an empty Sequential network, to add each layer to
        self.seq = TorchSequential()
        """ Sequential: The network itself, as a ``Sequential`` Module """

        # - Generate neuron arguments
        if neuron_model in [LIFTorchQAT, LIFExodus]:
            default_neuron_kwargs = {
                "spike_generation_fn": PeriodicExponential,
                "max_spikes_per_dt": max_spikes_per_dt,
            }

            if neuron_kwargs is not None:
                default_neuron_kwargs.update(neuron_kwargs)

            default_out_neuron_kwargs = copy(default_neuron_kwargs)
            default_out_neuron_kwargs.update(
                {
                    "max_spikes_per_dt": max_spikes_per_dt_out,
                }
            )

        # - Generate each set of weights and neurons in turn
        n_channels_in = n_channels
        lif_names = []
        for i, (n_hidden, n_tau) in enumerate(
            zip(size_hidden_layers, time_constants_per_layer)
        ):
            # - Generate time constants
            taus = [
                torch.tensor(
                    [(tau_syn_base / dt) ** j * dt for j in range(1, n_tau + 1)]
                )
                for _ in range(tau_repetitions[i])
            ]
            tau_syn_hidden = torch.hstack(taus)

            # if size of layer is not a multiple of the time constants connections of different time constants are
            # removed starting from the largest one
            tau_syn_hidden = tau_syn_hidden[:n_hidden]

            # round time constants to the values they will take when deploying to Xylo
            if quantize_time_constants:
                tau_syn_hidden_bitshift = [
                    torch.round(tau_to_bitshift(dt, tau_syn)[0]).int()
                    for tau_syn in tau_syn_hidden
                ]
                tau_syn_hidden = torch.tensor(
                    [
                        bitshift_to_tau(dt, dash_syn)[0].item()
                        for dash_syn in tau_syn_hidden_bitshift
                    ]
                )

            # - Generate a linear weight module
            lyr_weights =  LinearTorchQAT(shape=(n_channels_in, n_hidden), has_bias=False)
            n_channels_in = n_hidden

            # - Normalise weights by time constant and add to network
            with torch.no_grad():
                lyr_weights.weight.data = lyr_weights.weight.data * dt / tau_syn_hidden
            self.seq.append(lyr_weights, f"{i}_linear")

            # - Add the neuron layer to the network
            self.seq.append(
                neuron_model(
                    shape=(n_hidden, n_hidden),
                    tau_mem=tau_mem,
                    tau_syn=(
                        tau_syn_hidden
                        if train_time_constants
                        else Constant(tau_syn_hidden)
                    ),
                    bias=Constant(0.0),
                    threshold=threshold if train_threshold else Constant(threshold),
                    dt=dt,
                    **default_neuron_kwargs,
                ),
                f"{i}_neurons",
            )
            lif_names.append(f"{i}_neurons")

            # - Incorporate a dropout layer, if requested
            if p_dropout > 0.0:
                self.seq.append(
                    TimeStepDropout(shape=(n_hidden), p=p_dropout), f"{i}_dropout"
                )

        # - Add the output weight layer
        lyr_weights = LinearTorchQAT(shape=(n_hidden, n_classes), has_bias=False)
        with torch.no_grad():
            lyr_weights.weight.data = lyr_weights.weight.data * dt / tau_syn_out

        self.seq.append(lyr_weights, "out_linear")

        # - Add the output neuron layer
        self.seq.append(
            neuron_model(
                shape=(n_classes, n_classes),
                tau_mem=Constant(tau_mem),
                tau_syn=Constant(tau_syn_out),
                bias=Constant(0.0),
                threshold=Constant(threshold_out),
                dt=dt,
                **default_out_neuron_kwargs,
            ),
            "out_neurons",
        )
        lif_names.append(f"out_neurons")

        # Record names of neuron and output layers
        self.lif_names: List[str] = lif_names
        """ List[str]: A list of the neuron models present in this network, in evolution order. """

        self.label_last_LIF: str = lif_names[-1]
        """ str: The name of the readout neuron layer in this network. """

        # Dictionary for recording state
        self._record: bool = False
        """ bool: If ``True``, record the state trace during evolution """

        self._record_dict: dict = {}
        """ dict: The internal set of recorded state traces, if requested """

    # -- quantization-aware training state, persisted through state_dict -----

    @property
    def qat_alpha(self) -> float:
        """Blend between float (0.0) and fake-quantized (1.0) weights."""
        return float(self._qat_alpha)

    @qat_alpha.setter
    def qat_alpha(self, value):
        self._qat_alpha.fill_(float(value))

    @property
    def qat_enabled(self) -> bool:
        """Whether the forward pass fake-quantizes at all."""
        return bool(self._qat_enabled)

    @qat_enabled.setter
    def qat_enabled(self, value):
        self._qat_enabled.fill_(bool(value))

    @property
    def qat_quantize_decay(self) -> bool:
        """Whether the dash (bitshift) decays are fake-quantized as well."""
        return bool(self._qat_quantize_decay)

    @qat_quantize_decay.setter
    def qat_quantize_decay(self, value):
        self._qat_quantize_decay.fill_(bool(value))

    @property
    def qat_chip_dynamics(self) -> bool:
        """Whether the neurons run in the deployed chip's integer arithmetic,
        with the chip's one-step delay on hidden->hidden and hidden->readout
        spikes. See ``LIFTorchQAT._forward_chip``. Takes effect only with QAT
        enabled; meant for ``qat_alpha`` 1, when the weights are on the int8
        grid."""
        return bool(self._qat_chip_dynamics)

    @qat_chip_dynamics.setter
    def qat_chip_dynamics(self, value):
        self._qat_chip_dynamics.fill_(bool(value))

    def qat_state(self) -> dict:
        """The QAT settings as plain values, for logging and checkpoints."""
        return {
            "qat_enabled": self.qat_enabled,
            "qat_quantize_decay": self.qat_quantize_decay,
            "qat_alpha": self.qat_alpha,
            "qat_chip_dynamics": self.qat_chip_dynamics,
        }

    _QAT_BUFFERS = ("_qat_alpha", "_qat_enabled", "_qat_quantize_decay", "_qat_chip_dynamics")

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict,
                              missing_keys, unexpected_keys, error_msgs):
        # Checkpoints written before the QAT state became buffers do not carry
        # it, and a strict load_state_dict() would refuse them outright --
        # which is how every script in the projects using this loads a
        # checkpoint. Fill the gap with this network's current values, which
        # for a freshly built one is QAT off: exactly how such a checkpoint
        # always loaded. Whether that happened is recorded, so a careful
        # loader can supply the real values from the training config instead.
        # torch hands this method its own copy of the state dict, so adding
        # keys here does not touch the caller's.
        absent = [n for n in self._QAT_BUFFERS if prefix + n not in state_dict]
        for n in absent:
            state_dict[prefix + n] = getattr(self, n).detach().clone()
        self.qat_state_restored = not absent

        super()._load_from_state_dict(state_dict, prefix, local_metadata, strict,
                                      missing_keys, unexpected_keys, error_msgs)

    def as_graph(self):
        # - Return the graph from the ``Sequential`` network
        return self.seq.as_graph()

    def forward(self, data: torch.Tensor):
        # - Evolve the Sequential network

        # --- collect weights
        linear_modules = [
            m for k, m in self.seq.modules().items()
            if isinstance(m, LinearTorchQAT)
        ]
                
        # compute scales ONCE (or frozen)

        self.global_scale = self.compute_global_scale(linear_modules)
        self.output_scale = self.compute_output_scale(linear_modules)

        # PASS THE SCALES TO THE RESPECTIVE LINEAR MODULES
        for i, module in enumerate(linear_modules):
        
            module.qat_enabled = self.qat_enabled
            module.qat_alpha = self.qat_alpha
        
            if i == len(linear_modules) - 1:
                module.qat_scale = self.output_scale
            else:
                module.qat_scale = self.global_scale
                
    
        neuron_modules = []
        for key, module in self.seq.modules().items():
            if hasattr(module, "threshold"):
                neuron_modules.append(module)
                
        # PASS THE SCALES TO THE NEURON MODULES
        for i, module in enumerate(neuron_modules):
            module.qat_enabled = self.qat_enabled
            module.qat_alpha = self.qat_alpha
            module.qat_quantize_decay = self.qat_quantize_decay
            if hasattr(module, "qat_chip_dynamics"):
                # every layer but the readout hands its spikes on a step late
                module.qat_chip_dynamics = self.qat_chip_dynamics
                module.qat_delay_output = (self.qat_chip_dynamics
                                           and i < len(neuron_modules) - 1)

            if i == len(neuron_modules) - 1:
                module.qat_scale = self.output_scale
            else:
                module.qat_scale = self.global_scale


        # Forward pass
        out, _, record_dict = self.seq(data, record=self._record)

        # - If "vmem" output is requested, use this instead of spiking in the final layer
        if self.output == "vmem":
            out = record_dict[self.label_last_LIF]["vmem"]

        # - Modify the record dictionary to store the output
        if self._record:
            for key in record_dict.keys():
                if "output" in key:
                    record_dict[key] = out

        # - Keep a copy of the record dictionary
        self._record_dict = record_dict if self._record else {}

        # - Return the model output
        return out

    def evolve(self, input_data, record: bool = False):
        # - Store "record" state
        self._record = record or self.output == "vmem"

        # - Evolve network
        output, new_state, record_dict = super().evolve(input_data, record=self._record)

        # - Get recording dictionary
        record_dict = record_dict if record else {}

        # - Return
        return output, new_state, record_dict
    
    def fake_quant_global(self, W_in_list, W_rec_list, scale):
    
        def quantize(W):
            W_q = torch.round(W * scale).clamp(-127, 127) / scale
            return W + self.qat_alpha * (W_q - W).detach()
    
        W_in_q = [quantize(W) for W in W_in_list]
        W_rec_q = [quantize(W) for W in W_rec_list]
    
        return W_in_q, W_rec_q
    
    def fake_quant_output(self, W_out, scale):   
        W_q = torch.round(W_out * scale).clamp(-127, 127) / scale
        W_q = W_out + self.qat_alpha * (W_q - W_out).detach()
        
        return W_q
    
    def compute_global_scale(self, linear_modules):
        input_module = linear_modules[0]
        hidden_modules = linear_modules[1:-1]
    
        # collect all weights
        all_weights = torch.cat(
            [input_module.weight.reshape(-1)] +
            [m.weight.reshape(-1) for m in hidden_modules]
        )
    
        max_w = all_weights.abs().max()
    
        scale = 127.0 / (max_w + 1e-8)
    
        return scale
    
    def compute_output_scale(self, linear_modules):
        output_module = linear_modules[-1]
    
        max_w = output_module.weight.abs().max()
    
        scale_out = 127.0 / (max_w + 1e-8)
    
        return scale_out
    
    

