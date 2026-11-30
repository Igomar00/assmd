#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Mar 24 09:42:24 2025
Dataclases for file menagement in adaptive sampling protocol
@author: igor
"""
import os
import shutil
import time
import logging
from typing import Literal


def safe_copy(src, dest):
    times = [5, 30, 60, 180, 300]
    attempt = 0
    size = os.stat(src).st_size
    bname = os.path.basename(src)

    while attempt < 5:
        shutil.copy(src, dest)
        copied_size = os.stat(os.path.join(dest, bname)).st_size
        if copied_size == size:
            return os.path.join(dest, bname)
        else:
            time.sleep(times[attempt])
            attempt += 1
    raise RuntimeError(f"safe copy of {src} to {dest} failed")


class FileBase:
    def __init__(self, fid: int, path: str, protected: bool = False):
        self.fid = fid
        self.abs_path = os.path.abspath(path)
        self.filename = os.path.basename(path)
        self.is_dir = os.path.isdir(path)
        self.ext = os.path.splitext(self.filename)
        self.protected = protected
        if self.protected:
            st = os.stat(self.abs_path)
            self.mtime = st.st_mtime
            self.size = st.st_size
        self.tags = set()

    def changed(self):
        """True if the file is gone, or (protected files) its size differs from registration. The modification time is
        not compared: copies and moves between file systems change it without changing the file."""
        try:
            st = os.stat(self.abs_path)
        except OSError:  # gone, or unreadable (e.g. a broken mount on this node)
            return True
        return self.protected and st.st_size != self.size


class AdaptiveWorkplace:  # this system is weak when it comes to redundancy of file records, but i am too lazy to resolve it
    def __init__(self, root: str):
        if not os.path.exists(root):
            raise FileNotFoundError(
                f"Given working directory location doesnt exist: {root}"
            )
        self.root = FileBase(0, root)
        self.next_id = 1
        self.files = {0: self.root}
        self.tag_dict = {}

    def tag_file(self, fid: int, tags):
        if isinstance(tags, str):
            tags = [tags]
        for tag in tags:
            if tag not in self.tag_dict:
                self.tag_dict[tag] = set()
            self.tag_dict[tag].add(fid)
        self.files[fid].tags |= set(tags)

    def add_file(self, path: str, tags, protected: bool = False) -> int:
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"Given path for file registration doesnt exist: {path}"
            )
        fh = FileBase(self.next_id, path, protected)
        self.next_id += 1
        self.files[fh.fid] = fh
        self.tag_file(fh.fid, tags)
        return fh.fid

    def unregister_file(self, fid: int, remove: bool = False):
        if fid not in self.files:
            logging.getLogger(__name__).warning(f"No file with ID: {fid} to remove")
            return
        file_tags = self.files[fid].tags
        for tag in file_tags:
            self.tag_dict[tag].remove(fid)
        if remove:
            (
                os.rmdir(self.files[fid].abs_path)
                if self.files[fid].is_dir
                else os.remove(self.files[fid].abs_path)
            )
        self.files.pop(fid)

    def get_files_by_tags(self, tags, logic: Literal["or", "and", "contains"] = "and"):
        if isinstance(tags, str):
            tags = [tags]

        if logic == "and":
            if any([t not in self.tag_dict for t in tags]):
                raise RuntimeError(
                    "some of the tags are not present in any of registered files"
                )

        selected_fids = set()
        if logic == "contains":
            if len(tags) > 1:
                raise RuntimeError('"contains" works with single tag ')
            for tag in self.tag_dict:
                if tags[0] in tag:
                    selected_fids |= self.tag_dict[tag]
        else:
            tmp = []
            for tag in tags:
                tmp.append(self.tag_dict[tag])
            if logic == "and":
                selected_fids = set.intersection(*tmp)
            elif logic == "or":
                selected_fids = set.union(*tmp)
        if len(selected_fids) == 1:
            selected_fids = list(selected_fids)[0]
        elif len(selected_fids) == 0:
            raise RuntimeError(f'tags {tags} with logic "{logic}" dont match any file')
        return selected_fids

    def get_files(self, fids):
        if isinstance(fids, int):
            try:
                return self.files[fids]
            except KeyError:
                raise KeyError(f"Given ID {fids} does not point to a file")
        else:
            try:
                return [self.files[fid] for fid in fids]
            except KeyError:
                raise KeyError("One or more of requested IDs does not point to a file")

    def check_all_files(self) -> bool:
        """True (and the files logged) if any registered file is missing or a protected one changed size."""
        changed = [f.abs_path for f in self.files.values() if f.changed()]
        if changed:
            logging.getLogger(__name__).critical(
                f"{len(changed)} registered files are missing or changed, e.g.: {', '.join(changed[:10])}"
            )
        return bool(changed)
