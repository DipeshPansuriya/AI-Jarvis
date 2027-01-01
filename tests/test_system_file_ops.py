"""Row 2401 (lane K5): tier 2 file operations. Everything happens inside pytest's temp directory; the
Finder trash call is a fake runner that moves the item into a temp ``.Trash``. Hostile paths included."""

import os
import stat
import sys
import unicodedata
import zipfile
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from jarvis import file_ops as fo  # noqa: E402
from jarvis.desktop_control import CommandResult  # noqa: E402
from jarvis.shell_policy import PolicyError  # noqa: E402


@pytest.fixture
def world(tmp_path):
    home = tmp_path / "home"
    approved = home / "approved"
    outside = home / "outside"
    for d in (approved, outside, home / ".Trash", home / ".ssh", home / "Library"):
        d.mkdir(parents=True)
    (approved / "a.txt").write_text("hello a")
    (approved / "sub").mkdir()
    (approved / "sub" / "b.txt").write_text("hello b")
    (outside / "secret.txt").write_text("outside data")

    class W:
        pass

    w = W()
    w.home, w.approved, w.outside, w.trash = str(home), approved, outside, home / ".Trash"
    w.roots = fo.real_roots([str(approved)], w.home)
    w.limits = fo.Limits()
    return w


class FakeFinder:
    """osascript delete: moves the item into the temp Trash and prints where it went."""

    def __init__(self, trash, ok=True, answer=None):
        self.trash, self.ok, self.answer, self.calls = Path(trash), ok, answer, []

    def __call__(self, argv, timeout=20.0):
        self.calls.append(list(argv))
        if not self.ok:
            return CommandResult(list(argv), 1, "", "Finder got an error: not allowed (-1743)")
        src = Path(argv[-1])
        dest = self.trash / src.name
        n = 1
        while dest.exists() or dest.is_symlink():
            dest = self.trash / f"{src.name} {n}"
            n += 1
        os.rename(src, dest)
        return CommandResult(list(argv), 0, (self.answer or str(dest)) + "\n")


def plan(w, op, **kw):
    return fo.plan(op, w.roots, w.limits, w.home, **kw)


def run(w, p, runner=None):
    return fo.execute(p, w.roots, w.limits, w.home, runner=runner or FakeFinder(w.trash))


# ---------------------------------------------------------------- approving a folder

def test_validate_folder_accepts_a_normal_folder(world):
    assert fo.validate_folder(str(world.approved), world.home) == str(world.approved.resolve())


@pytest.mark.parametrize("bad", ["/", "~", "~/.ssh", "~/Library", "~/Library/Mobile Documents", "/System", "/usr/bin",
                                 "/private/etc", "/etc", "", "relative/dir", "~/does-not-exist"])
def test_validate_folder_refuses_dangerous_or_missing(world, bad):
    with pytest.raises(PolicyError):
        fo.validate_folder(bad.replace("~", world.home, 1) if bad.startswith("~") else bad, world.home)


def test_validate_folder_refuses_a_file_and_a_symlink_to_home(world, tmp_path):
    with pytest.raises(PolicyError):
        fo.validate_folder(str(world.approved / "a.txt"), world.home)
    link = tmp_path / "link-home"
    link.symlink_to(world.home)
    with pytest.raises(PolicyError):
        fo.validate_folder(str(link), world.home)
    ssh_link = world.approved / "ssh-link"
    ssh_link.symlink_to(Path(world.home) / ".ssh")
    with pytest.raises(PolicyError):
        fo.validate_folder(str(ssh_link), world.home)


def test_real_roots_skips_missing_and_dangerous(world):
    roots = fo.real_roots([str(world.approved), "/", "/nope/x", str(Path(world.home) / ".ssh")], world.home)
    assert roots == [str(world.approved.resolve())]


# ---------------------------------------------------------------- confinement

def test_inside_paths_resolve(world):
    got = fo.resolve_confined(str(world.approved / "sub" / "b.txt"), world.roots, home=world.home)
    assert got == str((world.approved / "sub" / "b.txt").resolve())
    assert fo.resolve_confined("~/approved/a.txt", world.roots, home=world.home) == str((world.approved / "a.txt").resolve())


@pytest.mark.parametrize("rel", ["../outside/secret.txt", "sub/../../outside/secret.txt", "/etc/passwd", "~/outside/secret.txt",
                                 "../approved-evil/x"])
def test_escape_attempts_are_refused(world, rel):
    arg = rel if rel.startswith(("/", "~")) else str(world.approved / rel)
    if rel.startswith("~"):
        arg = rel
    with pytest.raises(PolicyError):
        fo.resolve_confined(arg, world.roots, home=world.home)


def test_empty_path_is_refused(world):
    for bad in ("", "   "):
        with pytest.raises(PolicyError):
            fo.resolve_confined(bad, world.roots, home=world.home)


def test_prefix_sibling_is_not_inside(world):
    sibling = Path(world.home) / "approved-evil"
    sibling.mkdir()
    (sibling / "x.txt").write_text("x")
    with pytest.raises(PolicyError):
        fo.resolve_confined(str(sibling / "x.txt"), world.roots, home=world.home)


def test_symlink_leaf_pointing_outside_is_refused_for_reading(world):
    (world.approved / "evil").symlink_to(world.outside / "secret.txt")
    with pytest.raises(PolicyError):
        fo.resolve_confined(str(world.approved / "evil"), world.roots, home=world.home)


def test_symlinked_parent_pointing_outside_is_refused_for_new_files(world):
    (world.approved / "door").symlink_to(world.outside)
    with pytest.raises(PolicyError):
        fo.resolve_confined(str(world.approved / "door" / "new.txt"), world.roots, home=world.home, mode="new")
    with pytest.raises(PolicyError):
        fo.resolve_confined(str(world.approved / "door" / "secret.txt"), world.roots, home=world.home, mode="leaf")


def test_symlink_inside_pointing_inside_is_fine_for_reading(world):
    (world.approved / "ok").symlink_to(world.approved / "a.txt")
    assert fo.resolve_confined(str(world.approved / "ok"), world.roots, home=world.home).endswith("a.txt")


def test_leaf_mode_returns_the_link_itself_not_its_target(world):
    (world.approved / "lnk").symlink_to(world.outside / "secret.txt")
    got = fo.resolve_confined(str(world.approved / "lnk"), world.roots, home=world.home, mode="leaf")
    assert got == str(world.approved.resolve() / "lnk")


@pytest.mark.parametrize("name", ["．．/outside/secret.txt", "a‮txt.exe", "a​b", "a\nb",
                                  "~root/x", "x" * 2000])
def test_unicode_and_control_tricks_are_refused(world, name):
    arg = name if name.startswith("~") else str(world.approved) + "/" + name
    with pytest.raises(PolicyError):
        fo.resolve_confined(arg, world.roots, home=world.home, mode="new")


def test_non_string_paths_are_refused(world):
    for bad in (None, 5, b"/x", ["a"]):
        with pytest.raises(PolicyError):
            fo.resolve_confined(bad, world.roots, home=world.home)


def test_nfd_spelling_of_an_nfc_folder_is_still_inside_and_never_outside(world):
    nfc = unicodedata.normalize("NFC", "café")
    nfd = unicodedata.normalize("NFD", nfc)
    (world.approved / nfc).mkdir()
    (world.approved / nfc / "m.txt").write_text("m")
    arg = str(world.approved / nfd / "m.txt")
    try:
        got = fo.resolve_confined(arg, world.roots, home=world.home)
    except PolicyError:
        return  # a filesystem that distinguishes the spellings simply does not find it: also safe
    assert got.startswith(str(world.approved.resolve()))


def test_case_variant_never_resolves_outside(world):
    arg = str(world.approved).upper() + "/a.txt"
    try:
        got = fo.resolve_confined(arg, world.roots, home=world.home)
    except PolicyError:
        return
    assert os.path.samestat(os.stat(got), os.stat(world.approved / "a.txt"))


def test_case_variant_cannot_hide_a_folder_copied_into_itself(world):
    upper = str(world.approved / "sub").replace("sub", "SUB")
    try:
        plan(world, "copy", src=str(world.approved / "sub"), dst=upper + "/inner")
    except PolicyError:
        return  # refused (either "inside itself" or "not found" on a case-sensitive disk): both safe
    raise AssertionError("copied a folder into itself through a case variant")


def test_relative_path_needs_exactly_one_root(world):
    assert fo.resolve_confined("a.txt", world.roots, home=world.home) == str((world.approved / "a.txt").resolve())
    other = Path(world.home) / "second"
    other.mkdir()
    two = fo.real_roots([str(world.approved), str(other)], world.home)
    with pytest.raises(PolicyError):
        fo.resolve_confined("a.txt", two, home=world.home)


def test_no_roots_means_nothing_resolves(world):
    with pytest.raises(PolicyError):
        fo.resolve_confined(str(world.approved / "a.txt"), [], home=world.home)


# ---------------------------------------------------------------- read tier

def test_list_dir_caps_and_marks_links(world):
    for i in range(30):
        (world.approved / f"f{i:02}.txt").write_text("x")
    (world.approved / "lnk").symlink_to(world.outside)
    small = fo.Limits(max_list=10)
    out = fo.execute(fo.plan("list", world.roots, small, world.home, path=str(world.approved)), world.roots, small, world.home)
    names = [e["name"] for e in out.data["entries"]]
    assert len(names) == 10 and out.data["truncated"] is True
    out = run(world, plan(world, "list", path=str(world.approved)))
    kinds = {e["name"]: e["kind"] for e in out.data["entries"]}
    assert kinds["lnk"] == "link" and kinds["sub"] == "folder" and kinds["a.txt"] == "file"


def test_metadata_never_follows_a_link_out(world):
    (world.approved / "lnk").symlink_to(world.outside / "secret.txt")
    out = run(world, plan(world, "metadata", path=str(world.approved / "lnk")))
    assert out.data["kind"] == "link" and out.ok


def test_read_text_scrubs_secrets_and_caps(world):
    (world.approved / "n.txt").write_text("hi\napi_key=sk-abcdefghijklmnop1234567\n" + "z" * 5000)
    small = fo.Limits(max_read_bytes=1000)
    out = fo.execute(fo.plan("read", world.roots, small, world.home, path=str(world.approved / "n.txt")), world.roots, small, world.home)
    assert "sk-abcdefghijklmnop1234567" not in out.data["text"]
    assert out.data["truncated"] is True and len(out.data["text"]) < 1200


def test_read_refuses_binary_fifo_and_secret_names(world):
    (world.approved / "bin.dat").write_bytes(b"\x00\x01\x02abc")
    with pytest.raises(PolicyError):
        run(world, plan(world, "read", path=str(world.approved / "bin.dat")))
    os.mkfifo(world.approved / "pipe")
    with pytest.raises(PolicyError):
        plan(world, "read", path=str(world.approved / "pipe"))
    for name in (".env", ".env.local", "id_rsa", "server.pem", "my.key", ".netrc", "login.keychain-db", "creds.kdbx"):
        (world.approved / name).write_text("TOKEN=abc")
        with pytest.raises(PolicyError):
            plan(world, "read", path=str(world.approved / name))
        with pytest.raises(PolicyError):
            plan(world, "copy", src=str(world.approved / name), dst=str(world.approved / (name + ".copy")))


# ---------------------------------------------------------------- copy / move / rename / mkdir

def test_copy_file_never_overwrites_and_undo_trashes_the_copy(world):
    src, dst = world.approved / "a.txt", world.approved / "a2.txt"
    p = plan(world, "copy", src=str(src), dst=str(dst))
    assert str(src.resolve()) in p.text and str(dst.resolve()) in p.text
    out = run(world, p)
    assert out.ok and out.verified and dst.read_text() == "hello a"
    assert out.undo is not None and out.undo_confirm is True
    with pytest.raises(PolicyError):  # now it exists: no overwrite, ever
        plan(world, "copy", src=str(src), dst=str(dst))
    ok, detail = out.undo()
    assert ok and not dst.exists() and src.exists()
    assert any(world.trash.iterdir())


def test_copy_outside_either_end_is_refused(world):
    with pytest.raises(PolicyError):
        plan(world, "copy", src=str(world.outside / "secret.txt"), dst=str(world.approved / "got.txt"))
    with pytest.raises(PolicyError):
        plan(world, "copy", src=str(world.approved / "a.txt"), dst=str(world.outside / "leak.txt"))


def test_copy_folder_skips_links_and_enforces_caps_before_writing(world):
    (world.approved / "sub" / "lnk").symlink_to(world.outside / "secret.txt")
    p = plan(world, "copy", src=str(world.approved / "sub"), dst=str(world.approved / "sub2"))
    out = run(world, p)
    assert out.ok and (world.approved / "sub2" / "b.txt").exists() and not (world.approved / "sub2" / "lnk").exists()
    assert "skipped" in " ".join(out.evidence).lower() or out.data.get("skipped_links") == 1
    tiny = fo.Limits(max_files=1)
    with pytest.raises(PolicyError):
        fo.plan("copy", world.roots, tiny, world.home, src=str(world.approved / "sub"), dst=str(world.approved / "sub3"))
    assert not (world.approved / "sub3").exists()
    small = fo.Limits(max_total_bytes=3)
    with pytest.raises(PolicyError):
        fo.plan("copy", world.roots, small, world.home, src=str(world.approved / "sub"), dst=str(world.approved / "sub4"))


def test_copy_refuses_a_link_as_source_and_copy_into_itself(world):
    (world.approved / "lnk").symlink_to(world.approved / "a.txt")
    with pytest.raises(PolicyError):
        plan(world, "copy", src=str(world.approved / "lnk"), dst=str(world.approved / "l2"))
    with pytest.raises(PolicyError):
        plan(world, "copy", src=str(world.approved / "sub"), dst=str(world.approved / "sub" / "inner"))


def test_move_and_undo(world):
    src, dst = world.approved / "a.txt", world.approved / "sub" / "moved.txt"
    out = run(world, plan(world, "move", src=str(src), dst=str(dst)))
    assert out.ok and out.verified and dst.exists() and not src.exists()
    assert out.undo is not None
    ok, _ = out.undo()
    assert ok and src.exists() and not dst.exists()


def test_move_never_overwrites_and_undo_refuses_if_origin_is_taken(world):
    (world.approved / "other.txt").write_text("o")
    with pytest.raises(PolicyError):
        plan(world, "move", src=str(world.approved / "a.txt"), dst=str(world.approved / "other.txt"))
    out = run(world, plan(world, "move", src=str(world.approved / "a.txt"), dst=str(world.approved / "z.txt")))
    (world.approved / "a.txt").write_text("someone made a new a.txt")
    ok, detail = out.undo()
    assert not ok and (world.approved / "z.txt").exists() and (world.approved / "a.txt").read_text().startswith("someone")


def test_move_refuses_the_approved_folder_itself_and_outside(world):
    with pytest.raises(PolicyError):
        plan(world, "move", src=str(world.approved), dst=str(world.outside / "x"))
    with pytest.raises(PolicyError):
        plan(world, "move", src=str(world.approved / "a.txt"), dst=str(world.outside / "x"))
    with pytest.raises(PolicyError):
        plan(world, "move", src=str(world.approved / "sub"), dst=str(world.approved / "sub" / "deeper"))


def test_move_a_symlink_moves_the_link_not_the_target(world):
    (world.approved / "lnk").symlink_to(world.outside / "secret.txt")
    out = run(world, plan(world, "move", src=str(world.approved / "lnk"), dst=str(world.approved / "lnk2")))
    assert out.ok and (world.approved / "lnk2").is_symlink() and (world.outside / "secret.txt").exists()


def test_rename_validates_the_new_name(world):
    out = run(world, plan(world, "rename", src=str(world.approved / "a.txt"), new_name="renamed.txt"))
    assert out.ok and (world.approved / "renamed.txt").exists()
    ok, _ = out.undo()
    assert ok and (world.approved / "a.txt").exists()
    for bad in ("../x", "a/b", "", ".", "..", "x\x00y", "a​b", "n" * 300, "‮x"):
        with pytest.raises(PolicyError):
            plan(world, "rename", src=str(world.approved / "a.txt"), new_name=bad)
    with pytest.raises(PolicyError):
        plan(world, "rename", src=str(world.approved / "sub"), new_name="a.txt")  # exists


def test_mkdir_and_undo_via_trash(world):
    out = run(world, plan(world, "mkdir", path=str(world.approved / "newdir")))
    assert out.ok and out.verified and (world.approved / "newdir").is_dir()
    with pytest.raises(PolicyError):
        plan(world, "mkdir", path=str(world.approved / "newdir"))
    with pytest.raises(PolicyError):
        plan(world, "mkdir", path=str(world.approved / "no" / "parent" / "here"))
    ok, _ = out.undo()
    assert ok and not (world.approved / "newdir").exists()


# ---------------------------------------------------------------- zip / unzip

def test_zip_a_folder_skips_links_secrets_and_itself(world):
    (world.approved / "sub" / "lnk").symlink_to(world.outside / "secret.txt")
    (world.approved / "sub" / ".env").write_text("TOKEN=abc")
    out = run(world, plan(world, "zip", src=str(world.approved / "sub"), dst=str(world.approved / "sub.zip")))
    assert out.ok
    with zipfile.ZipFile(world.approved / "sub.zip") as z:
        names = z.namelist()
    assert any(n.endswith("b.txt") for n in names) and not any("lnk" in n or ".env" in n for n in names)
    with pytest.raises(PolicyError):
        plan(world, "zip", src=str(world.approved / "sub"), dst=str(world.approved / "sub.zip"))  # exists


def test_zip_into_the_source_folder_does_not_include_itself(world):
    out = run(world, plan(world, "zip", src=str(world.approved / "sub"), dst=str(world.approved / "sub" / "me.zip")))
    assert out.ok
    with zipfile.ZipFile(world.approved / "sub" / "me.zip") as z:
        assert not any(n.endswith("me.zip") for n in z.namelist())


def _make_zip(path, members):
    with zipfile.ZipFile(path, "w") as z:
        for name, data in members:
            if isinstance(name, zipfile.ZipInfo):
                z.writestr(name, data)
            else:
                z.writestr(name, data)


def test_unzip_ok_and_undo(world):
    _make_zip(world.approved / "ok.zip", [("d/x.txt", "x"), ("y.txt", "y")])
    out = run(world, plan(world, "unzip", src=str(world.approved / "ok.zip"), dst=str(world.approved / "out")))
    assert out.ok and (world.approved / "out" / "d" / "x.txt").read_text() == "x"
    ok, _ = out.undo()
    assert ok and not (world.approved / "out").exists()


@pytest.mark.parametrize("member", ["../evil.txt", "/abs/evil.txt", "a/../../evil.txt", "..\\evil.txt", "ok/../../../x",
                                    "a‮b.txt"])
def test_unzip_slip_members_are_refused_and_nothing_is_written(world, member):
    zp = world.approved / "bad.zip"
    with zipfile.ZipFile(zp, "w") as z:
        z.writestr("fine.txt", "ok")
        info = zipfile.ZipInfo("tmp")
        info.filename = member
        z.writestr(info, "evil")
    with pytest.raises(PolicyError):
        plan(world, "unzip", src=str(zp), dst=str(world.approved / "o"))
    assert not (world.approved / "o").exists() and not (world.approved.parent / "evil.txt").exists()


def test_unzip_refuses_symlink_members_and_name_collisions(world):
    zp = world.approved / "lnk.zip"
    with zipfile.ZipFile(zp, "w") as z:
        info = zipfile.ZipInfo("link")
        info.external_attr = (stat.S_IFLNK | 0o777) << 16
        z.writestr(info, str(world.outside / "secret.txt"))
    with pytest.raises(PolicyError):
        plan(world, "unzip", src=str(zp), dst=str(world.approved / "o1"))
    zp2 = world.approved / "dup.zip"
    with zipfile.ZipFile(zp2, "w") as z:
        z.writestr("Readme.txt", "1")
        z.writestr("README.TXT", "2")
    with pytest.raises(PolicyError):
        plan(world, "unzip", src=str(zp2), dst=str(world.approved / "o2"))


def test_unzip_bomb_and_count_caps(world):
    zp = world.approved / "bomb.zip"
    with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("big.bin", b"\0" * 5_000_000)
    with pytest.raises(PolicyError):
        fo.plan("unzip", world.roots, fo.Limits(max_unzip_bytes=1_000_000), world.home, src=str(zp), dst=str(world.approved / "b1"))
    with pytest.raises(PolicyError):  # ratio bomb even under the byte cap
        fo.plan("unzip", world.roots, fo.Limits(max_unzip_bytes=50_000_000, max_ratio=50), world.home,
                src=str(zp), dst=str(world.approved / "b2"))
    many = world.approved / "many.zip"
    with zipfile.ZipFile(many, "w") as z:
        for i in range(20):
            z.writestr(f"f{i}.txt", "x")
    with pytest.raises(PolicyError):
        fo.plan("unzip", world.roots, fo.Limits(max_files=5), world.home, src=str(many), dst=str(world.approved / "b3"))


def test_unzip_refuses_existing_destination_and_non_zip(world):
    (world.approved / "notzip.zip").write_text("nope")
    with pytest.raises(PolicyError):
        plan(world, "unzip", src=str(world.approved / "notzip.zip"), dst=str(world.approved / "o"))
    _make_zip(world.approved / "ok.zip", [("x.txt", "x")])
    with pytest.raises(PolicyError):
        plan(world, "unzip", src=str(world.approved / "ok.zip"), dst=str(world.approved / "sub"))


# ---------------------------------------------------------------- trash

def test_trash_goes_through_finder_never_rm_and_undo_restores(world):
    finder = FakeFinder(world.trash)
    p = plan(world, "trash", path=str(world.approved / "a.txt"))
    assert "Trash" in p.text and str(world.approved.resolve() / "a.txt") in p.text
    out = run(world, p, runner=finder)
    assert out.ok and out.verified and not (world.approved / "a.txt").exists()
    assert finder.calls and finder.calls[0][0] == "osascript" and finder.calls[0][-1].endswith("a.txt")
    assert (world.trash / "a.txt").exists()
    ok, _ = out.undo()
    assert ok and (world.approved / "a.txt").read_text() == "hello a"


def test_trash_refuses_root_outside_and_missing(world):
    for target in (world.approved, world.outside / "secret.txt", world.approved / "nope.txt", Path("/"), Path(world.home)):
        with pytest.raises(PolicyError):
            plan(world, "trash", path=str(target))


def test_trash_refuses_a_symlink_because_finder_may_follow_it(world):
    (world.approved / "lnk").symlink_to(world.outside / "secret.txt")
    with pytest.raises(PolicyError):
        plan(world, "trash", path=str(world.approved / "lnk"))
    assert (world.outside / "secret.txt").exists()


def test_trash_finder_failure_is_failed_and_nothing_is_deleted(world):
    out = run(world, plan(world, "trash", path=str(world.approved / "a.txt")), runner=FakeFinder(world.trash, ok=False))
    assert not out.ok and (world.approved / "a.txt").exists() and out.undo is None


def test_trash_with_a_lying_answer_is_not_verified(world):
    out = run(world, plan(world, "trash", path=str(world.approved / "a.txt")),
              runner=FakeFinder(world.trash, answer=str(world.outside / "somewhere-else")))
    assert out.ok and not out.verified  # the file is gone but the Trash spot cannot be confirmed
    assert out.undo is None


def test_restore_never_leaves_the_approved_folders(world):
    out = run(world, plan(world, "trash", path=str(world.approved / "a.txt")))
    # someone replaces the approved folder with a link to somewhere else before Undo runs
    os.rename(world.approved, str(world.approved) + "-gone")
    os.symlink(world.outside, world.approved)
    ok, detail = out.undo()
    assert not ok and not (world.outside / "a.txt").exists()


def test_plan_fingerprint_changes_when_the_source_is_swapped(world):
    p1 = plan(world, "trash", path=str(world.approved / "a.txt"))
    (world.approved / "a.txt").unlink()
    (world.approved / "a.txt").write_text("a different file with the same name")
    p2 = plan(world, "trash", path=str(world.approved / "a.txt"))
    assert p1.fingerprint != p2.fingerprint


def test_execute_refuses_a_plan_whose_source_changed_after_the_yes(world):
    p = plan(world, "move", src=str(world.approved / "a.txt"), dst=str(world.approved / "m.txt"))
    (world.approved / "a.txt").unlink()
    (world.approved / "a.txt").write_text("swapped")
    with pytest.raises(PolicyError):
        run(world, p)
    assert (world.approved / "a.txt").read_text() == "swapped" and not (world.approved / "m.txt").exists()


# ---- row 2416 (R12): a key / password file is never moved, renamed or trashed (that would be the way to read it) -----

@pytest.mark.parametrize("name", [".env", "id_rsa", "server.pem", ".env.local", "creds.key", ".netrc"])
@pytest.mark.parametrize("op, extra", [("move", {"dst": "moved.txt"}), ("rename", {"new_name": "notes.txt"}), ("trash", {})])
def test_sensitive_source_is_refused_for_move_rename_trash(world, name, op, extra):
    secret = world.approved / name
    secret.write_text("TOP SECRET")
    args = {"path": str(secret)} if op == "trash" else {"src": str(secret)}
    for key, value in extra.items():
        args[key] = str(world.approved / value) if key == "dst" else value
    with pytest.raises(PolicyError):
        plan(world, op, **args)
    assert secret.read_text() == "TOP SECRET"


def test_ordinary_names_still_move_rename_trash(world):
    (world.approved / "plain.txt").write_text("x")
    assert plan(world, "rename", src=str(world.approved / "plain.txt"), new_name="plain2.txt")
    assert plan(world, "move", src=str(world.approved / "plain.txt"), dst=str(world.approved / "sub" / "plain.txt"))
    assert plan(world, "trash", path=str(world.approved / "plain.txt"))
