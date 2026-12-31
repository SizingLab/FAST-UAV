"""
FAST-OAD misses the models that are imported before it loads its plugins: load them before the
tests import anything.
"""

import fastoad.api as oad

oad.RegisterOpenMDAOSystem.get_provider_ids()
