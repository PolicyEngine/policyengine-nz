"""Store a value as Core stores one that a formula calculates.

From policyengine-core 3.26.6, Core refuses NaN in an input to a float or int
variable, so NaN reaches the model's numeric formulas only from a calculated
value. The tests that check how the formulas treat NaN store it this way.
"""

import numpy as np
from policyengine_core import periods


def store_as_calculated(simulation, name, period, values):
    """Replace any input of name for period with values and mark them as calculated."""
    simulation.delete_arrays(name, period)
    simulation.get_holder(name).put_in_cache(
        np.asarray(values), periods.period(period), derived=True
    )
