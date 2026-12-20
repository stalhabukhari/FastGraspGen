"""
`python data.py -cn data_summary` uses `configs/data_summary.yaml` (data_dir, split_fp,
test_split_fp) to determine the dataset being used for training and validation.
Then reports the following numbers:
- Total number of object categories
- Total number of object instances across all categories
- Total number of good grasps across all object instances
The same numbers are also computed separately for the training and validation splits.
No file is created or written to; the script only prints the numbers to the console.

The held-out test set (`test_split_fp`, the split `python eval.py` loads for
`split=test`) is reported the same way, as a separate scope.

Counting rule: an object file counts only if it has at least one good grasp;
files whose simulated grasps all failed are ignored, and an instance drops out
only when every one of its files is ignored. Every scope is verified to cover
exactly the objects listed in its split file.
"""

from pathlib import Path

from rich import print
from rich.progress import track as rich_trackbar
from rich.table import Table

from lib_data import common as cmn
from lib_data.dataset_acronym import AcronymGrasps

SEEN_SPLITS = ["train", "val"]

COUNT_KEYS = ["instances", "files", "grasps", "good_grasps"]


def grasp_files_per_instance(data_dir, objects):
    """Flatten a {category: {object_id: [grasp_file, ...]}} tree.

    Mirrors the flattening in AcronymPcSdfDataset.__init__, so one entry here is
    exactly one dataset item. An object instance (mesh id) may contribute several
    files, one per mesh scale.
    """
    entries = []
    for objcat, objcat_data in objects.items():
        for objid, fnames in objcat_data.items():
            for fname in fnames:
                assert fname.startswith(f"{objcat}_{objid}_"), (
                    f"Grasp file {fname} inconsistent with category/instance "
                    f"{objcat}/{objid}"
                )
                fp = Path(data_dir) / "grasps" / objcat / fname
                assert fp.exists(), f"Non-existent grasp file: {fp}"
                entries.append((objcat, objid, fp))
    fps = [fp for *_, fp in entries]
    assert len(set(fps)) == len(fps), "Duplicate grasp file entries in the split"
    return entries


def collect_scope(data_dir, objects, desc):
    """Per-category record of the objects that carry at least one good grasp.

    Grasp labels come from AcronymGrasps, the same loader the training dataset
    uses, so "good" here is identical to the grasps the model is trained on
    (ACRONYM flex `object_in_gripper` == 1; Eppner et al. 2021, arXiv:2011.09584).
    Files with zero good grasps are ignored rather than counted; they are kept in
    `ignored` so the scope can still be reconciled against its split file.
    """
    record = {
        objcat: {
            "instances": set(),
            "files": set(),
            "ignored": set(),
            "grasps": 0,
            "good_grasps": 0,
        }
        for objcat in objects
    }

    for objcat, objid, fp in rich_trackbar(
        grasp_files_per_instance(data_dir, objects), description=desc
    ):
        grasp_obj = AcronymGrasps(str(fp), data_dir=data_dir)
        n_good = grasp_obj.good_grasps.shape[0]
        n_bad = grasp_obj.bad_grasps.shape[0]
        assert (
            n_good + n_bad == grasp_obj.success.shape[0]
        ), f"Grasp success labels are not binary in: {fp}"

        cat_record = record[objcat]
        if n_good == 0:
            cat_record["ignored"].add(fp.name)
            continue

        cat_record["instances"].add(objid)
        cat_record["files"].add(fp.name)
        cat_record["grasps"] += grasp_obj.grasps.shape[0]
        cat_record["good_grasps"] += n_good

    return record


def counts_from_record(record):
    """Per-category counts, dropping categories left with no usable object."""
    return {
        objcat: {
            "instances": len(cat_record["instances"]),
            "files": len(cat_record["files"]),
            "grasps": cat_record["grasps"],
            "good_grasps": cat_record["good_grasps"],
        }
        for objcat, cat_record in sorted(record.items())
        if cat_record["files"]
    }


def merge_counts(counts_per_scope):
    """Sum per-category counts across scopes; valid only for disjoint scopes."""
    merged = {}
    for counts in counts_per_scope:
        for objcat, cat_counts in counts.items():
            acc = merged.setdefault(objcat, {key: 0 for key in COUNT_KEYS})
            for key, val in cat_counts.items():
                acc[key] += val
    return dict(sorted(merged.items()))


def totals(counts):
    tot = {"categories": len(counts)}
    tot.update(
        {key: sum(c[key] for c in counts.values()) for key in COUNT_KEYS},
    )
    return tot


def verify_scope(name, objects, info, source_fp, record):
    """Check that the scope covers exactly the objects listed in its split file.

    The `objects:` tree is the source of truth: it is what the dataset loads.
    Anything not accounted for as either counted or ignored-for-zero-good-grasps
    is a hard error. The `info:` block is derived metadata that may be stale, so
    it is only cross-checked and reported, never trusted.
    """
    counted, ignored, listed_files = 0, 0, 0
    info_mismatch = []

    for objcat, objcat_data in objects.items():
        listed_ids = set(objcat_data)
        listed_names = {f for fnames in objcat_data.values() for f in fnames}
        cat_record = record[objcat]

        seen_names = cat_record["files"] | cat_record["ignored"]
        assert seen_names == listed_names, (
            f"[{name}] {objcat}: files loaded do not match {source_fp}; "
            f"missing {sorted(listed_names - seen_names)}, "
            f"unexpected {sorted(seen_names - listed_names)}"
        )
        seen_ids = {fname.split("_")[1] for fname in seen_names}
        assert seen_ids == listed_ids, (
            f"[{name}] {objcat}: instances loaded do not match {source_fp}; "
            f"missing {sorted(listed_ids - seen_ids)}, "
            f"unexpected {sorted(seen_ids - listed_ids)}"
        )

        counted += len(cat_record["files"])
        ignored += len(cat_record["ignored"])
        listed_files += len(listed_names)

        if info is not None and objcat in info:
            if info[objcat]["instances"] != len(listed_ids):
                info_mismatch.append(
                    f"{objcat}.instances: yaml {info[objcat]['instances']} "
                    f"vs actual {len(listed_ids)}"
                )
            if info[objcat]["files"] != len(listed_names):
                info_mismatch.append(
                    f"{objcat}.files: yaml {info[objcat]['files']} "
                    f"vs actual {len(listed_names)}"
                )

    assert counted + ignored == listed_files
    if info is not None:
        for objcat in set(info) - set(objects):
            info_mismatch.append(f"{objcat}: in `info:` but absent from `objects:`")

    listed_cats = {cat for cat, data in objects.items() if data}
    listed_ids = sum(len(data) for data in objects.values())
    counted_cats = {cat for cat, data in record.items() if data["files"]}
    counted_ids = totals(counts_from_record(record))["instances"]

    print(f"[bold]{name}[/bold] vs {source_fp}")
    print(
        f"  objects listed: {len(listed_cats)} categories, {listed_ids} instances, "
        f"{listed_files} files [green]-> all loaded and accounted for[/green]"
    )
    if ignored:
        print(
            f"  ignored (zero good grasps): {ignored} files "
            f"(categories left unusable: {len(listed_cats - counted_cats)}, "
            f"instances left unusable: {listed_ids - counted_ids})"
        )
    else:
        print("  ignored (zero good grasps): none, every listed file is usable")
    if info_mismatch:
        print(
            f"  [yellow]stale `info:` block in {source_fp} disagrees "
            f"({len(info_mismatch)} entries) - not used for any reported number:[/yellow]"
        )
        for line in info_mismatch:
            print(f"    {line}")
    elif info is not None:
        print("  `info:` block in the yaml agrees with the objects listed")


def report_curation_filter(data_dir, objects_per_scope, label):
    """Grasp files present on disk but absent from the split files, and why.

    get_grasp_files(..., filter_good_grasps=True) drops files with no successful
    grasp at curation time, so they never reach a split file. Verified here
    rather than assumed, since it defines what the reported counts mean.
    """
    in_split, in_split_ids, categories = set(), set(), set()
    for objects in objects_per_scope:
        for objcat, objcat_data in objects.items():
            categories.add(objcat)
            for objid, fnames in objcat_data.items():
                in_split_ids.add((objcat, objid))
                in_split.update(fnames)

    on_disk = [
        fp
        for objcat in sorted(categories)
        for fp in sorted((Path(data_dir) / "grasps" / objcat).glob("*.h5"))
    ]
    excluded = [fp for fp in on_disk if fp.name not in in_split]
    for fp in excluded:
        n_good = AcronymGrasps(str(fp), data_dir=data_dir).good_grasps.shape[0]
        assert n_good == 0, (
            f"File on disk is absent from the split despite having "
            f"{n_good} good grasps: {fp}"
        )
    excluded_ids = {
        (fp.parent.name, fp.name.split("_")[1])
        for fp in excluded
        if (fp.parent.name, fp.name.split("_")[1]) not in in_split_ids
    }

    print(f"[bold]{label}[/bold]: {len(on_disk):,} grasp files on disk")
    print(
        f"  never curated into a split (zero good grasps): {len(excluded):,} files, "
        f"of which {len(excluded_ids):,} object instances have no good grasp at all"
    )


def print_table(counts, title):
    table = Table(title=title, title_justify="left", header_style="bold")
    table.add_column("Category")
    table.add_column("Instances", justify="right")
    table.add_column("Grasp files", justify="right")
    table.add_column("Grasps", justify="right")
    table.add_column("Good grasps", justify="right")
    table.add_column("Good [%]", justify="right")

    def row(label, c, style=""):
        pct = 100 * c["good_grasps"] / c["grasps"]
        cells = [
            label,
            f"{c['instances']:,}",
            f"{c['files']:,}",
            f"{c['grasps']:,}",
            f"{c['good_grasps']:,}",
            f"{pct:.1f}",
        ]
        table.add_row(*(f"[{style}]{x}[/{style}]" if style else x for x in cells))

    for objcat, cat_counts in counts.items():
        row(objcat, cat_counts)

    tot = totals(counts)
    table.add_section()
    row(f"All {tot['categories']} categories", tot, style="bold")
    print(table)


def print_headline(name, tot):
    print(f"[bold]{name}[/bold]")
    print(f"  Object categories                 : {tot['categories']:,}")
    print(f"  Object instances (unique mesh ids): {tot['instances']:,}")
    print(f"  Good grasps                       : {tot['good_grasps']:,}")


def summarize(data_dir, split_fp, test_split_fp):

    splitted = cmn.parse_yaml_file(split_fp)
    assert set(splitted["objects"]) == set(
        SEEN_SPLITS
    ), f"Unexpected splits in {split_fp}: {list(splitted['objects'])}"
    curated_test = cmn.parse_yaml_file(test_split_fp)

    scopes = {
        split: {
            "objects": splitted["objects"][split],
            "info": splitted["info"].get(split),
            "source": split_fp,
        }
        for split in SEEN_SPLITS
    }
    scopes["test"] = {
        "objects": curated_test["objects"],
        "info": curated_test.get("info"),
        "source": test_split_fp,
    }

    cmn.print_highlight("Dataset summary")
    print(f"Data dir       : {data_dir}")
    print(f"Train/val split: {split_fp}")
    print(f"Test split     : {test_split_fp}")

    records = {
        name: collect_scope(data_dir, scope["objects"], f"Reading {name} grasps")
        for name, scope in scopes.items()
    }
    counts = {name: counts_from_record(record) for name, record in records.items()}
    for name, scope_counts in counts.items():
        assert scope_counts, f"Scope has no usable grasp files: {name}"

    ids = {
        name: {(cat, oid) for cat, objs in scope["objects"].items() for oid in objs}
        for name, scope in scopes.items()
    }
    overlap = ids["train"] & ids["val"]
    assert not overlap, f"Object instances shared by train and val: {sorted(overlap)}"
    test_overlap = (ids["train"] | ids["val"]) & ids["test"]
    assert not test_overlap, f"Test instances also in train/val: {sorted(test_overlap)}"
    seen_cats = {cat for name in SEEN_SPLITS for cat in counts[name]}
    test_cats = set(counts["test"])

    print()
    cmn.print_highlight("Coverage check against the split files")
    for name, scope in scopes.items():
        verify_scope(
            name, scope["objects"], scope["info"], scope["source"], records[name]
        )
    print(
        f"train/val and test share no object instance and no category "
        f"(test categories are held out: {', '.join(sorted(test_cats))})"
        if not (seen_cats & test_cats)
        else f"[yellow]categories shared by train/val and test: "
        f"{sorted(seen_cats & test_cats)}[/yellow]"
    )

    print()
    report_curation_filter(
        data_dir, [scopes[s]["objects"] for s in SEEN_SPLITS], "Train/val categories"
    )
    report_curation_filter(data_dir, [scopes["test"]["objects"]], "Test categories")

    counts_seen = merge_counts(counts[split] for split in SEEN_SPLITS)
    print()
    print_table(counts_seen, "Train + val, per category")
    print()
    print_table(counts["train"], "Training split, per category")
    print()
    print_table(counts["val"], "Validation split, per category")
    print()
    print_table(counts["test"], "Test set (held-out categories), per category")

    tot = {name: totals(scope_counts) for name, scope_counts in counts.items()}
    tot_seen = totals(counts_seen)
    for key in COUNT_KEYS:
        assert tot_seen[key] == tot["train"][key] + tot["val"][key], key

    print()
    cmn.print_highlight("Headline numbers")
    print_headline("Train + val", tot_seen)
    print_headline("Training split", tot["train"])
    print_headline("Validation split", tot["val"])
    print_headline("Test set (held-out categories)", tot["test"])


def data_summary(cfg):
    """Prints the summary described above for cfg (configs/data_summary.yaml)."""
    summarize(cfg.data_dir, Path(cfg.split_fp), Path(cfg.test_split_fp))
