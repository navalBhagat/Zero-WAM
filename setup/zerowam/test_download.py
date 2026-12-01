"""CPU-only tests without Hub credentials/network: python setup/zerowam/test_download.py."""

from pathlib import Path
import json
import tempfile
import unittest
import sys
from types import SimpleNamespace
from unittest.mock import patch

from download import (
    additional_bytes,
    evaluation_files,
    reference_files,
    link_destination,
    select_files,
    main,
)


class DownloadTests(unittest.TestCase):
    def test_eval_only_selects_fixed_references(self):
        refs = evaluation_files()
        self.assertEqual(len(refs), 7 * 20 * 2)
        names = refs + [
            "icl_configs/ICL_config_robotwin.json",
            "robotwin_data/task/latents/x.pth",
            "human_latents/robotwin/unneeded.pth",
            "agibot_data/data.tar.zst",
        ]
        selected = select_files(names, "dataset", "eval")
        self.assertEqual(
            set(selected), set(refs + ["icl_configs/ICL_config_robotwin.json"])
        )

    def test_missing_reference_is_an_error(self):
        with self.assertRaises(RuntimeError):
            select_files([], "dataset", "eval")

    def test_robotwin_profile_excludes_external_data(self):
        names = [
            "robotwin_data/task/latents/x.pth",
            "human_data/robotwin/a.mp4",
            "agibot_data/a",
        ]
        self.assertEqual(select_files(names, "dataset", "robotwin"), sorted(names[:2]))

    def test_seen_task_download_is_separate_from_eval(self):
        refs = reference_files(seen=True, tasks=["adjust_bottle"])
        self.assertEqual(len(refs), 40)
        robot = "robotwin_data/adjust_bottle-demo_clean_collect_200-1000/data/chunk-000/episode_000001.parquet"
        meta = "robotwin_data/meta/action_stats.json"
        other = "robotwin_data/open_microwave-demo_clean_collect_200-1000/data/episode.parquet"
        names = refs + [robot, meta, other, "icl_configs/ICL_config_robotwin.json"]
        video = "robotwin_data/adjust_bottle-demo_clean_collect_200-1000/videos/chunk-000/observation.images.cam_high/episode_000001.mp4"
        selected = select_files(names + [video], "dataset", "seen", ["adjust_bottle"])
        self.assertEqual(
            set(selected), {n for n in names if n != other and not n.endswith(".mp4")}
        )
        with self.assertRaises(
            ValueError, msg="Held-out tasks must not enter seen downloads"
        ):
            reference_files(seen=True, tasks=["open_microwave"])
        with self.assertRaises(RuntimeError):
            select_files(refs, "dataset", "seen", ["adjust_bottle"])

    def test_complete_pairing_selection_includes_extra_latents_without_videos(self):
        from download import paired_reference_files

        with tempfile.TemporaryDirectory() as directory:
            config = Path(directory) / "pairings.json"
            config.write_text(
                json.dumps(
                    dict(
                        samples=[
                            dict(
                                status_info=dict(
                                    video_rel_path="adjust_bottle-clean/episode_000001.mp4"
                                ),
                                human_video_path="human_data/robotwin/extra/video.mp4",
                            )
                        ]
                    )
                )
            )
            latent = "human_latents/robotwin/extra/video.pth"
            self.assertEqual(
                paired_reference_files(config, [latent], ["adjust_bottle"]), {latent}
            )
            with self.assertRaises(RuntimeError):
                paired_reference_files(config, [], ["adjust_bottle"])

    def test_all_seen_references(self):
        self.assertEqual(len(reference_files(seen=True)), 854 * 2)

    def test_completed_files_are_not_budgeted_twice(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "ok").write_bytes(b"abc")
            (root / "partial").write_bytes(b"x")
            self.assertEqual(
                additional_bytes({"ok": 3, "partial": 5, "new": 7}, root), 12
            )
            with self.assertRaises(RuntimeError):
                additional_bytes({"unknown": None}, root)

    def test_links_never_replace_existing_content(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            target = root / "target"
            target.mkdir()
            link = root / "repo/link"
            link_destination(link, target)
            link_destination(link, target)
            with self.assertRaises(RuntimeError):
                link_destination(link, root / "different")
            existing = root / "existing"
            existing.mkdir()
            with self.assertRaises(RuntimeError):
                link_destination(existing, target)

    def test_plan_never_transfers_and_download_resumes_saved_revision(self):
        with tempfile.TemporaryDirectory() as directory:
            revisions = []
            transfers = []

            class API:
                def whoami(self):
                    return {"name": "test"}

                def repo_info(self, repo, **kwargs):
                    revisions.append(kwargs["revision"])
                    return SimpleNamespace(
                        sha="fixed-commit",
                        siblings=[SimpleNamespace(rfilename="config.json", size=3)],
                    )

            def download_file(**kwargs):
                transfers.append(kwargs)
                destination = Path(kwargs["local_dir"])
                destination.mkdir(exist_ok=True)
                (destination / kwargs["filename"]).write_bytes(b"abc")

            fake = SimpleNamespace(HfApi=API, hf_hub_download=download_file)
            argv = ["download.py", "checkpoint", "--storage-root", directory]
            with (
                patch.dict(sys.modules, {"huggingface_hub": fake}),
                patch.dict("os.environ"),
            ):
                with patch.object(sys, "argv", argv):
                    main()
                self.assertFalse(transfers)
                with patch.object(
                    sys, "argv", argv + ["--download", "--quota-free-gib", "0"]
                ):
                    with self.assertRaises(RuntimeError):
                        main()
                self.assertFalse(transfers)
                with patch.object(
                    sys, "argv", argv + ["--download", "--quota-free-gib", "3"]
                ):
                    main()
                with patch.object(sys, "argv", argv):
                    main()
            self.assertEqual(revisions[-1], "fixed-commit")
            self.assertEqual(len(transfers), 1)
            self.assertEqual(transfers[0]["filename"], "config.json")
            self.assertEqual(transfers[0]["revision"], "fixed-commit")


if __name__ == "__main__":
    unittest.main()
