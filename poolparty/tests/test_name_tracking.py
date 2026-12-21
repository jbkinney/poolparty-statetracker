"""Tests for Party name and ID tracking functionality."""

import pytest

import poolparty as pp


class TestPoolNameTracking:
    """Tests for pool name tracking in Party."""

    def test_pool_registered_by_id(self):
        """Pool is registered in _pools_by_id list."""
        with pp.Party() as party:
            pool = pp.from_seq("ACGT")
            assert party._pools_by_id[0] is pool

    def test_pool_registered_by_name(self):
        """Pool is registered in _pools_by_name dict."""
        with pp.Party() as party:
            pool = pp.from_seq("ACGT")
            assert party._pools_by_name[pool.name] is pool

    def test_get_pool_by_id(self):
        """Can retrieve pool by ID."""
        with pp.Party() as party:
            pool = pp.from_seq("ACGT")
            assert party.get_pool_by_id(pool._id) is pool

    def test_get_pool_by_name(self):
        """Can retrieve pool by name."""
        with pp.Party() as party:
            pool = pp.from_seq("ACGT").named("my_pool")
            assert party.get_pool_by_name("my_pool") is pool

    def test_pool_name_uniqueness(self):
        """Pool names must be unique."""
        with pp.Party() as party:
            pp.from_seq("ACGT").named("unique_name")
            with pytest.raises(ValueError, match="Pool name 'unique_name' already exists"):
                pp.from_seq("TGCA").named("unique_name")

    def test_pool_rename_updates_tracking(self):
        """Renaming a pool updates the party's name dict."""
        with pp.Party() as party:
            pool = pp.from_seq("ACGT").named("old_name")
            assert party.get_pool_by_name("old_name") is pool
            pool.name = "new_name"
            assert party.get_pool_by_name("new_name") is pool
            with pytest.raises(KeyError):
                party.get_pool_by_name("old_name")

    def test_pool_rename_to_same_name_allowed(self):
        """Renaming a pool to its current name is allowed."""
        with pp.Party() as party:
            pool = pp.from_seq("ACGT").named("same_name")
            pool.name = "same_name"  # Should not raise
            assert pool.name == "same_name"

    def test_pool_rename_to_duplicate_raises(self):
        """Renaming a pool to another pool's name raises error."""
        with pp.Party() as party:
            pool1 = pp.from_seq("ACGT").named("name1")
            pool2 = pp.from_seq("TGCA").named("name2")
            with pytest.raises(ValueError, match="Pool name 'name1' already exists"):
                pool2.name = "name1"

    def test_multiple_pools_tracked(self):
        """Multiple pools are tracked correctly."""
        with pp.Party() as party:
            pool1 = pp.from_seq("ACGT").named("pool_a")
            pool2 = pp.from_seq("TGCA").named("pool_b")
            pool3 = pp.from_seq("GGGG").named("pool_c")
            assert len(party._pools_by_id) == 3
            assert len(party._pools_by_name) == 3
            assert party.get_pool_by_id(0) is pool1
            assert party.get_pool_by_id(1) is pool2
            assert party.get_pool_by_id(2) is pool3


class TestOperationNameTracking:
    """Tests for operation name tracking in Party."""

    def test_op_registered_by_id(self):
        """Operation is registered in _ops_by_id list."""
        with pp.Party() as party:
            pool = pp.from_seq("ACGT")
            op = pool.operation
            assert party._ops_by_id[0] is op

    def test_op_registered_by_name(self):
        """Operation is registered in _ops_by_name dict."""
        with pp.Party() as party:
            pool = pp.from_seq("ACGT")
            op = pool.operation
            assert party._ops_by_name[op.name] is op

    def test_get_op_by_id(self):
        """Can retrieve operation by ID."""
        with pp.Party() as party:
            pool = pp.from_seq("ACGT")
            op = pool.operation
            assert party.get_op_by_id(op.id) is op

    def test_get_op_by_name(self):
        """Can retrieve operation by name."""
        with pp.Party() as party:
            pool = pp.from_seq("ACGT")
            op = pool.operation
            assert party.get_op_by_name(op.name) is op

    def test_op_name_uniqueness(self):
        """Operation names must be unique."""
        with pp.Party() as party:
            pool1 = pp.from_seq("ACGT")
            pool1.operation.name = "unique_op"
            pool2 = pp.from_seq("TGCA")
            with pytest.raises(ValueError, match="Operation name 'unique_op' already exists"):
                pool2.operation.name = "unique_op"

    def test_op_rename_updates_tracking(self):
        """Renaming an operation updates the party's name dict."""
        with pp.Party() as party:
            pool = pp.from_seq("ACGT")
            op = pool.operation
            old_name = op.name
            op.name = "new_op_name"
            assert party.get_op_by_name("new_op_name") is op
            with pytest.raises(KeyError):
                party.get_op_by_name(old_name)

    def test_op_rename_to_same_name_allowed(self):
        """Renaming an operation to its current name is allowed."""
        with pp.Party() as party:
            pool = pp.from_seq("ACGT")
            op = pool.operation
            original_name = op.name
            op.name = original_name  # Should not raise
            assert op.name == original_name

    def test_op_rename_updates_counter_name(self):
        """Renaming an operation updates its counter's name."""
        with pp.Party() as party:
            # Use sequential mode operation which has its own state
            pool = pp.from_seqs(["ACGT", "TGCA"], mode="sequential")
            op = pool.operation
            op.name = "renamed_op"
            assert op.state.name == "renamed_op.state"


class TestSeparateNamespaces:
    """Tests that pool and operation names are in separate namespaces."""

    def test_pool_and_op_can_share_name(self):
        """A pool and operation can have the same name."""
        with pp.Party() as party:
            pool = pp.from_seq("ACGT").named("shared_name")
            pool.operation.name = "shared_name"  # Should not raise
            assert pool.name == "shared_name"
            assert pool.operation.name == "shared_name"

    def test_get_pool_vs_op_by_shared_name(self):
        """Separate lookups for pools and operations with same name."""
        with pp.Party() as party:
            pool = pp.from_seq("ACGT").named("shared_name")
            pool.operation.name = "shared_name"
            assert party.get_pool_by_name("shared_name") is pool
            assert party.get_op_by_name("shared_name") is pool.operation
            assert party.get_pool_by_name("shared_name") is not party.get_op_by_name("shared_name")


class TestRetrievalErrors:
    """Tests for error handling in retrieval methods."""

    def test_get_pool_by_invalid_id(self):
        """Getting pool by invalid ID raises IndexError."""
        with pp.Party() as party:
            pp.from_seq("ACGT")
            with pytest.raises(IndexError):
                party.get_pool_by_id(999)

    def test_get_pool_by_invalid_name(self):
        """Getting pool by invalid name raises KeyError."""
        with pp.Party() as party:
            pp.from_seq("ACGT")
            with pytest.raises(KeyError):
                party.get_pool_by_name("nonexistent")

    def test_get_op_by_invalid_id(self):
        """Getting operation by invalid ID raises IndexError."""
        with pp.Party() as party:
            pp.from_seq("ACGT")
            with pytest.raises(IndexError):
                party.get_op_by_id(999)

    def test_get_op_by_invalid_name(self):
        """Getting operation by invalid name raises KeyError."""
        with pp.Party() as party:
            pp.from_seq("ACGT")
            with pytest.raises(KeyError):
                party.get_op_by_name("nonexistent")


class TestNameComposition:
    """Tests for set_name_sep, prefix_index and prefix_order."""

    @staticmethod
    def _names(pool, **kwargs):
        return list(pool.to_df(num_cycles=1, seed=0, show_progress=False, **kwargs)["name"])

    def test_default_separator_is_underscore(self):
        """An operation's index follows its prefix after an underscore."""
        with pp.Party():
            pool = pp.from_seqs(["AA"], seq_names=["s0"]).mutagenize(
                num_mutations=1, mode="random", num_states=2, prefix="sub"
            )
            assert self._names(pool) == ["s0.sub_0", "s0.sub_1"]

    def test_set_name_sep(self):
        """set_name_sep replaces the underscore between prefix and index."""
        with pp.Party():
            pp.set_name_sep("_v")
            pool = pp.from_seqs(["AA"], seq_names=["s0"]).mutagenize(
                num_mutations=1, mode="random", num_states=2, prefix="sub"
            )
            assert self._names(pool) == ["s0.sub_v0", "s0.sub_v1"]

    def test_prefix_index_false_drops_the_index(self):
        """labeled(index=False) leaves the prefix alone in the name."""
        with pp.Party():
            seeds = pp.from_seqs(["AA"], seq_names=["s0"])
            sub = seeds.mutagenize(num_mutations=1, mode="random", num_states=2, prefix="sub")
            stack = pp.stack([sub]).labeled(prefix="lib", index=False)
            assert self._names(stack) == ["s0.sub_0.lib", "s0.sub_1.lib"]

    def test_prefix_order_reorders_the_name(self):
        """Lower prefix_order comes first, whatever the DAG order."""
        with pp.Party():
            seeds = pp.from_seqs(["AA"], seq_names=["s0"]).labeled(order=2)
            sub = seeds.mutagenize(
                num_mutations=1, mode="random", num_states=2, prefix="sub"
            ).labeled(order=3)
            stack = pp.stack([sub]).labeled(prefix="lib", index=False, order=0)
            assert self._names(stack) == ["lib.s0.sub_0", "lib.s0.sub_1"]

    def test_equal_order_keeps_dag_order(self):
        """Operations left at the default order are named sources first."""
        with pp.Party():
            seeds = pp.from_seqs(["AA"], seq_names=["s0"])
            sub = seeds.mutagenize(num_mutations=1, mode="random", num_states=2, prefix="sub")
            stack = pp.stack([sub], prefix="st")
            assert self._names(stack) == ["s0.sub_0.st_0", "s0.sub_1.st_0"]

    def test_labeled_sets_prefix_and_returns_self(self):
        """labeled() can give an operation its prefix and chains."""
        with pp.Party():
            seeds = pp.from_seqs(["AA"], seq_names=["s0"])
            sub = seeds.mutagenize(num_mutations=1, mode="random", num_states=2)
            assert sub.labeled(prefix="sub") is sub
            assert self._names(sub) == ["s0.sub_0", "s0.sub_1"]

    def test_prefix_sep_overrides_name_sep(self):
        """labeled(sep=...) sets the separator for one operation only."""
        with pp.Party():
            pp.set_name_sep("_v")
            seeds = pp.from_seqs(["AA"], seq_names=["s0"])
            sub = seeds.mutagenize(num_mutations=1, mode="random", num_states=2, prefix="sub")
            rep = sub.repeat(2, prefix="rep").labeled(sep="")
            assert self._names(rep)[:2] == ["s0.sub_v0.rep0", "s0.sub_v0.rep1"]
