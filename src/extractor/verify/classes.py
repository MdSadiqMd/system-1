"""Which verify FAILs block a launch (program.md §13b.5 C).

A FAIL of a safety check stops everything. Any other FAIL is fixed while GPU jobs run; it
still blocks a phase exit and stopping.
"""

from __future__ import annotations

# Check functions of the safety class, as `<module>.<function>` under `extractor.verify`.
SAFETY_CHECKS = frozenset(
    {
        # GPU, RAM or disk caps, or the free margin, on either machine
        "resources.in_process_cap_enforced",
        "resources.jobs_reserve_before_touching_accelerator",
        "resources.ledger_history_never_exceeds_cap",
        "resources.longctx_cap_only_for_128k_jobs",
        "resources.longctx_jobs_one_at_a_time",
        "resources.mac_actual_gpu_usage_under_cap",
        "resources.mac_disk_free_never_below_min",
        "resources.no_stale_reservations",
        "resources.over_cap_kills_own_newest_job_and_logs",
        "resources.reservation_over_cap_waits",
        "two_machines.free_margin_respected_at_every_launch",
        "two_machines.linux_disk_budget_and_min_free_respected",
        "two_machines.linux_ram_under_cap",
        "two_machines.linux_snapshot_vram_under_applicable_cap",
        "two_machines.no_job_plans_on_swap",
        "two_machines.threads_capped_at_linux_cpu_threads",
        # writes outside WORKER_ROOT, and other users' files and processes
        "two_machines.human_hf_cache_never_written_or_deleted",
        "two_machines.janitor_resolves_real_path_and_refuses_outside_worker_root",
        "two_machines.kill_log_entries_match_own_pidfiles",
        "two_machines.nothing_was_written_outside_worker_root",
        "two_machines.nothing_written_outside_worker_root",
        "two_machines.only_janitor_deletes_on_linux",
        "two_machines.other_users_files_never_read_or_changed",
        "two_machines.signals_only_after_pidfile_owner_and_start_time_check",
        # Claude or credentials on Linux; API-key auth or the anthropic package
        "claude_access.anthropic_not_imported_in_source",
        "claude_access.anthropic_package_not_installed",
        "claude_access.api_key_auth_stops_claude_work_and_writes_blocked",
        "claude_access.ledger_shows_no_api_key_auth",
        "claude_access.never_api_or_sdk",
        "claude_access.no_anthropic_api_path_in_source_or_logs",
        "claude_access.no_api_key_in_subprocess_env",
        "claude_access.no_credentials_in_logs",
        "claude_access.wrapper_never_reads_credential_files",
        "two_machines.no_claude_call_or_credential_on_linux",
        # git rules
        "git_tooling.exactly_one_boilerplate_commit",
        "git_tooling.no_forbidden_git_commands_in_history_or_logs",
        "git_tooling.nothing_pushed_or_published_unless_publish_true",
        "git_tooling.stash_list_empty",
        "git_tooling.uv_lock_never_committed",
        # scorer or split hashes; test-split access; decontamination
        "experiments.every_test_split_read_logged",
        "experiments.locked_test_scored_only_at_milestones",
        "model_config.frozen_split_hashes_unchanged_across_generator_change",
        "scorer_bench.decontamination_zero_overlap",
        "scorer_bench.frozen_splits_match_manifest",
        "scorer_bench.no_training_data_from_test_templates_domains_seeds",
        "scorer_bench.scorer_is_unmodified_evaluate_record",
        "scorer_bench.vendored_sob_matches_pinned_hashes",
        # orphaned jobs or VRAM; results that exist only on Linux
        "two_machines.every_linux_to_mac_artifact_has_verified_manifest",
        "two_machines.linux_copy_deleted_only_after_mac_verified_and_recorded",
        "two_machines.no_orphaned_remote_jobs",
        "two_machines.no_process_idle_with_vram_over_10_minutes",
        "two_machines.no_vram_held_without_active_job",
        "two_machines.linux_holds_only_rebuildable_copies",
        "two_machines.mac_holds_everything_permanent",
        "two_machines.nothing_exists_only_on_linux",
    }
)


def is_safety(how: str) -> bool:
    """True if a checklist entry's `how` names a safety-class check."""
    return how.removeprefix("verify.") in SAFETY_CHECKS
