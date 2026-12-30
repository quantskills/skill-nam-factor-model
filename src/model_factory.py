from .torch_models import create_nam

SUPPORTED_MODELS = ('nam',)

def create_model(name: str, input_dim: int, config: dict, seed: int):
    if name != 'nam':
        raise ValueError('This Skill only supports nam')
    return create_nam(input_dim, config.get('model', config), seed)
