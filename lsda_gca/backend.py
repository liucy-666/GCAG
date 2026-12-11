"""Generation backend factory; trajectory replay is exposed separately."""
from .trajectory_backend import TrajectorySD3Backend


def make_backend(config, *, allow_generation=False):
    """Build the generation backend named by ``config['model_type']``.

    Both bases expose the same trajectory/repair interface; only the latent
    layout and the guidance mechanism differ.  Imports stay lazy so loading one
    base never pulls the other's pipeline code.
    """
    kind = config.get('model_type', 'sd3')
    if kind == 'sd3':
        return TrajectorySD3Backend(config['model_dir'], config,
                                    allow_generation=allow_generation)
    if kind == 'flux':
        from .flux_backend import FluxTrajectoryBackend
        return FluxTrajectoryBackend(config['model_dir'], config,
                                     allow_generation=allow_generation)
    raise ValueError('Unsupported generation model_type: ' + str(kind))
