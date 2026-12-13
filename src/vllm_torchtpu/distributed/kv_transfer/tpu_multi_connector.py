"""TPU Multi Connector wrapper for combining disagg and offloading."""

from typing import Any

from vllm.distributed.kv_transfer.kv_connector.v1.multi_connector import MultiConnector


class TPUMultiConnector(MultiConnector):
    """MultiConnector combining TPURaidenConnector (disaggregation) with
    TPURaidenOffloadingConnector (offloading).

    Children must be listed explicitly in
    ``kv_connector_extra_config["connectors"]``. No defaults are synthesized:
    upstream classmethods (``get_required_kvcache_layout``,
    ``requires_piecewise_for_cudagraph``) parse the original config before
    the connector is instantiated, so children injected at init time would
    be invisible to them.
    """

    @property
    def completes_loads_on_scheduler(self) -> bool:
        """Whether a child completes finished loads on the scheduler, so that
        poll_and_complete_transfers does anything."""
        return any(
            getattr(c, "poll_and_complete_transfers", None) is not None
            for c in self._connectors
        )

    def poll_and_complete_transfers(self, scheduler: Any) -> int:
        """Forward the schedule-start completion poll to every child that has
        one (the Raiden offloading connector); returns the requests released.
        Transfers between engines keep their per-rank worker reports."""
        released = 0
        for c in self._connectors:
            poll = getattr(c, "poll_and_complete_transfers", None)
            if poll is not None:
                released += poll(scheduler)
        return released

    @property
    def pp_empty_steps_droppable(self) -> bool:
        """Whether a pipeline engine may drop a step without tokens whose
        metadata is empty for every child: only when every child allows it
        (core/pp_early_load_completion.py checks each child's metadata)."""
        return bool(self._connectors) and all(
            getattr(c, "pp_empty_steps_droppable", False) for c in self._connectors
        )

    def register_runner(self, runner) -> None:
        # torchtpu extension unknown to upstream MultiConnector: forward it to
        # the children, or the Raiden child never gets a runner and fails with
        # "register_runner must be called before transfer" on the first load.
        for c in self._connectors:
            fn = getattr(c, "register_runner", None)
            if fn is not None:
                fn(runner)

    def register_held_sends(self) -> None:
        """Forward the runner's post-dispatch registration call
        (TPU_RAIDEN_STAGE3_REGISTER_AFTER_DISPATCH) to every child that holds
        sends (the Raiden connector)."""
        for c in self._connectors:
            fn = getattr(c, "register_held_sends", None)
            if fn is not None:
                fn()

    def get_block_ids_with_load_errors_group_index(self) -> int | None:
        """Return the KV cache group shared by all children's load errors.

        Failed block ids are unioned by upstream
        ``get_block_ids_with_load_errors``; this index only tells the
        scheduler which group's block table those ids resolve against.
        One scalar cannot scope two groups, so conflicting child indices
        raise instead of mis-scoping.
        """
        index: int | None = None
        for c in self._connectors:
            fn = getattr(c, "get_block_ids_with_load_errors_group_index", None)
            if fn is None:
                continue
            child_index = fn()
            if child_index is None:
                continue
            if index is not None and child_index != index:
                raise RuntimeError(
                    "Conflicting KV-load-error group indices across child "
                    f"connectors: {index} vs {child_index}; cannot scope "
                    "invalid blocks to a single cache group"
                )
            index = child_index
        return index
