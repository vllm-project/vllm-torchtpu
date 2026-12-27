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

    def register_runner(self, runner) -> None:
        # torchtpu extension unknown to upstream MultiConnector: forward it to
        # the children, or the Raiden child never gets a runner and fails with
        # "register_runner must be called before transfer" on the first load.
        for c in self._connectors:
            fn = getattr(c, "register_runner", None)
            if fn is not None:
                fn(runner)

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

    @property
    def publishes_sends_only(self) -> bool:
        """Deferrable past the forward's dispatch (TPUModelRunner
        `_kv_sends_deferrable`) only when every child is."""
        return bool(self._connectors) and all(
            getattr(c, "publishes_sends_only", False) for c in self._connectors
        )

    @property
    def publishes_sends_async(self) -> bool:
        """A child registers its sends on a publisher thread (publish_sends)."""
        return any(getattr(c, "publishes_sends_async", False) for c in self._connectors)

    def publish_sends(self, metadata: Any) -> None:
        """Hands each publishing child its part of a forward step's metadata."""
        for c, child_metadata in zip(self._connectors, metadata.metadata, strict=True):
            if getattr(c, "publishes_sends_async", False):
                c.publish_sends(child_metadata)

    def fence_kv_writes(self) -> Any:
        """The one fencing child's fence; start_load_kv hands it to every
        child, and the others ignore it."""
        fencing = [c for c in self._connectors if hasattr(c, "fence_kv_writes")]
        if len(fencing) > 1:
            raise RuntimeError(
                "more than one child connector fences KV writes; one kv_fence "
                "cannot serve them all"
            )
        return fencing[0].fence_kv_writes() if fencing else None
