"""Optional learned features/matches; model packages are imported only by the CLI.

Neutral artifacts preserve image-local feature IDs. OpenSfM conversion and robust
verification live separately from inference so the two Python environments can differ.
"""
