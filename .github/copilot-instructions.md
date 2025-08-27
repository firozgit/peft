# PEFT Development Guide for AI Agents

## Environment Setup
Use conda environment `azureml_py38_PT_TF` for all development work:
```bash
conda activate azureml_py38_PT_TF
```

## Project Architecture

### Core Components
- **`src/peft/`**: Main library code with modular tuner architecture
- **`src/peft/tuners/`**: Individual PEFT method implementations (LoRA, AdaLoRA, IA3, etc.)
- **`src/peft/peft_model.py`**: Primary wrapper classes for integrating PEFT with base models
- **`src/peft/config.py`**: Base configuration system used by all tuners
- **`src/peft/mapping.py`**: Registry system connecting PEFT types to implementations

### Tuner Pattern
Each tuner follows a consistent pattern:
```
tuners/{method}/
├── __init__.py       # Exports config and model classes
├── config.py         # {Method}Config dataclass extending PeftConfig
├── model.py          # {Method}Model implementing the tuner logic
└── layer.py          # {Method}Layer for module-level implementations
```

### Key Design Principles
- **Adapter Pattern**: PEFT wraps base models without modifying original weights
- **Modular Tuners**: Each method is self-contained in its tuner directory
- **Config-Driven**: All behavior controlled through dataclass configurations
- **Layer Targeting**: Use `target_modules` to specify which layers to adapt

## Development Workflows

### Testing
```bash
# Full test suite
make test

# GPU-specific tests
make tests_core_single_gpu
make tests_core_multi_gpu

# Example tests  
make tests_examples_single_gpu
```

### Code Quality
```bash
# Format and lint
make style
make quality

# Manual checks
ruff check src/ tests/
ruff format src/ tests/
```

### Adding New Tuners
1. Create directory: `src/peft/tuners/{new_method}/`
2. Implement: `config.py`, `model.py`, `layer.py`, `__init__.py`
3. Register in `src/peft/tuners/__init__.py`
4. Add to `PEFT_TYPE_TO_*` mappings in `src/peft/mapping.py`
5. Add tests in `tests/test_{new_method}.py`

## Configuration Patterns

### Standard Config Structure
```python
@dataclass
class MethodConfig(PeftConfig):
    # Method-specific parameters
    r: int = 16                           # Rank/size parameter
    target_modules: Union[List[str], str] # Layers to adapt
    task_type: TaskType = None            # Model task type
    
    # Common patterns
    bias: str = "none"                    # Bias handling
    modules_to_save: List[str] = None     # Additional modules to train
```

### Target Module Patterns
- **Attention layers**: `["q_proj", "v_proj", "k_proj", "o_proj"]`
- **MLP layers**: `["gate_proj", "up_proj", "down_proj"]`  
- **All linear**: `"all-linear"` shorthand
- **Regex patterns**: `r".*\.attention\..*"` for complex targeting

## Testing Conventions

### Test Structure
- `tests/test_{method}.py`: Core functionality tests
- `tests/test_common_gpu.py`: GPU-specific shared tests
- `tests/test_gpu_examples.py`: End-to-end example tests
- Test markers: `@pytest.mark.single_gpu_tests`, `@pytest.mark.multi_gpu_tests`

### Example Test Pattern
```python
def test_method_config():
    config = MethodConfig(r=8, target_modules=["q_proj"])
    assert config.r == 8

def test_method_integration():
    model = AutoModelForCausalLM.from_pretrained("gpt2")
    config = MethodConfig()
    peft_model = get_peft_model(model, config)
    assert hasattr(peft_model, "peft_config")
```

## Integration Points

### Model Loading Pattern
```python
# Training
base_model = AutoModelForCausalLM.from_pretrained(model_id)
peft_model = get_peft_model(base_model, config)

# Inference  
base_model = AutoModelForCausalLM.from_pretrained(model_id)
model = PeftModel.from_pretrained(base_model, adapter_path)
```

### Quantization Integration
PEFT integrates with quantized models via `prepare_model_for_kbit_training()`:
```python
model = prepare_model_for_kbit_training(model)
model = get_peft_model(model, config)
```

## Common Debugging Patterns

### Check Trainable Parameters
```python
model.print_trainable_parameters()
# Output: trainable params: X || all params: Y || trainable%: Z
```

### Adapter State Management
```python
model.disable_adapters()  # Use base model
model.enable_adapters()   # Use adapted model
model.set_adapter("adapter_name")  # Switch adapters
```

### Memory Debugging
Use memory tracking utilities in examples:
```python
from examples.causal_language_modeling.peft_lora_clm_accelerate_ds_zero3_offload import b2mb
```
