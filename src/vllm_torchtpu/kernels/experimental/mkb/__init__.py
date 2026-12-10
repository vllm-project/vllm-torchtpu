# SPDX-License-Identifier: Apache-2.0
"""Decode megakernel (MKB): the whole backbone decode in one gridless pallas_call (design:
mm31-report levers/megakernel/DESIGN.md). Stages reuse the served kernel bodies through stage.run."""
