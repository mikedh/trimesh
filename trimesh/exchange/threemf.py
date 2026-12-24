import io
import uuid
import zipfile
from collections import defaultdict

import numpy as np

from .. import graph, util
from ..constants import log
from ..units import to_inch
from ..util import unique_name

# standard 3MF core specification allowed metadata names
_METADATA_NAMES = {
    "Title",
    "Designer",
    "Description",
    "Copyright",
    "LicenseTerms",
    "Rating",
    "CreationDate",
    "ModificationDate",
    "Application",
}

# every value the 3MF core specification allows for `unit`
_UNITS = ("micron", "millimeter", "centimeter", "inch", "foot", "meter")

# relationship type of the 3D model part in `_rels/.rels`
_MODEL_RELATIONSHIP = "http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel"
# production extension attribute referencing an object in another model part
_PATH_ATTRIB = "{http://schemas.microsoft.com/3dmanufacturing/production/2015/06}path"


def _read_mesh(mesh):
    """
    Read a `<mesh ` XML element into Numpy vertices and faces.

    This is generally the most expensive operation in the load as it
    has to operate in Python-space on every single vertex and face.

    Parameters
    ----------
    mesh : lxml.etree.Element
      Input mesh element with `vertex` and `triangle` children.

    Returns
    ----------
    vertex_array : (n, 3) float64
      Vertices
    face_array : (n, 3) int64
      Indexes of vertices forming triangles.
    """
    # get the XML elements for vertices and faces
    vertices = mesh.find("{*}vertices")
    faces = mesh.find("{*}triangles")

    # get every value as a flat space-delimited string
    # this is very sensitive as it is large, i.e. it is
    # much faster with the full list comprehension before
    # the `.join` as the giant string can be fully allocated
    vs = " ".join(
        [
            f"{i.attrib['x']} {i.attrib['y']} {i.attrib['z']}"
            for i in vertices.iter("{*}vertex")
        ]
    )
    # convert every value to floating point in one-shot rather than in a loop
    v_array = np.fromstring(vs, dtype=np.float64, sep=" ").reshape((-1, 3))

    # do the same behavior for faces but as an integer
    fs = " ".join(
        [
            f"{i.attrib['v1']} {i.attrib['v2']} {i.attrib['v3']}"
            for i in faces.iter("{*}triangle")
        ]
    )
    f_array = np.fromstring(fs, dtype=np.int64, sep=" ").reshape((-1, 3))

    return v_array, f_array


def root_model_path(archive: dict) -> str:
    """
    Find the root model part named by the `3dmodel` relationship
    in `_rels/.rels` or the spec default `3d/3dmodel.model`.

    Parameters
    ------------
    archive
      {lower case part name : file-like}

    Returns
    ------------
    name
      Lower case name of the root model part.
    """
    try:
        archive["_rels/.rels"].seek(0)
        return next(
            r.attrib["Target"].strip("/").lower()
            for _, r in etree.iterparse(
                archive["_rels/.rels"], tag="{*}Relationship", **XML_PARSER_OPTIONS
            )
            if r.attrib.get("Type") == _MODEL_RELATIONSHIP
        )
    except (KeyError, StopIteration):
        return "3d/3dmodel.model"


def load_3MF(file_obj, postprocess=True, **kwargs):
    """
    Load a 3MF formatted file into a Trimesh scene.

    Parameters
    ------------
    file_obj : file-like
      Contains 3MF formatted data

    Returns
    ------------
    kwargs : dict
      Constructor arguments for `trimesh.Scene`
    """

    # {lower case part name: BytesIO} as part names are case-insensitive
    archive = {
        k.lower(): v for k, v in util.decompress(file_obj, file_type="zip").items()
    }
    # model parts to parse, extended as components reference other parts
    root_path = root_model_path(archive)
    parts = [root_path]

    # read root attributes only from XML first
    _event, root = next(
        etree.iterparse(
            archive[root_path], tag=("{*}model"), events=("start",), **XML_PARSER_OPTIONS
        )
    )
    # collect unit information from the tree
    # the default units are defined by the specification
    metadata = {"units": root.attrib.get("unit", "millimeters")}

    # { mesh id : mesh name}
    id_name = {}
    # { mesh id: (n,3) float vertices}
    v_seq = defaultdict(list)
    # { mesh id: (n,3) int faces}
    f_seq = defaultdict(list)
    # components are objects that contain other objects
    # {id : [other ids]}
    components = defaultdict(list)
    # load information about the scene graph
    # each instance is a single geometry
    build_items = []

    # keep track of names we can use
    consumed_counts = {}
    consumed_names = set()
    # {(part, object id): name of the object referencing it}
    hints = {}

    # object IDs are only unique within their own model part so key
    # every object by `(part, id)` and lazily parse each referenced part
    # in one loop as `parts` is extended while the loop consumes it
    archive[root_path].seek(0)
    elements = (
        (part, obj)
        for part in parts
        for _, obj in etree.iterparse(
            archive[part],
            tag=("{*}metadata", "{*}object", "{*}build"),
            events=("end",),
            **XML_PARSER_OPTIONS,
        )
    )
    for part, obj in elements:
        # parse model-level metadata, preferring the root part
        if obj.tag.endswith("metadata"):
            if (
                obj.getparent().tag.endswith("model")
                and obj.attrib.get("name") in _METADATA_NAMES
            ):
                metadata.setdefault(obj.attrib["name"], obj.text or "")
            continue

        # parse objects
        if "object" in obj.tag:
            # id is mandatory
            index = (part, obj.attrib["id"])

            # start with stored name
            # apparently some exporters name multiple meshes
            # the same thing so check to see if it's been used
            name = unique_name(
                obj.attrib.get("name", hints.get(index, index[1])),
                consumed_names,
                consumed_counts,
            )
            consumed_names.add(name)
            # store name reference on the index
            id_name[index] = name

            # if the object has actual geometry data parse here
            for mesh in obj.iter("{*}mesh"):
                v, f = _read_mesh(mesh)
                v_seq[index].append(v)
                f_seq[index].append(f)

            # components are references to other geometries
            # optionally in another part named by the `path` attrib
            for c in obj.iter("{*}component"):
                key = (
                    c.attrib.get(_PATH_ATTRIB, part).strip("/").lower(),
                    c.attrib["objectid"],
                )
                hints.setdefault(key, obj.attrib.get("name", key[1]))
                if key[0] in archive and key[0] not in parts:
                    parts.append(key[0])
                components[index].append((key, _attrib_to_transform(c.attrib)))

        # parse build
        if "build" in obj.tag:
            # scene graph information stored here, aka "build" the scene
            for item in obj.iter("{*}item"):
                # get a transform from the item's attributes
                transform = _attrib_to_transform(item.attrib)
                partnumber = item.attrib.get("partnumber", None)
                # the index of the geometry this item instantiates
                build_items.append(
                    ((part, item.attrib["objectid"]), transform, partnumber)
                )

    # have one mesh per 3MF object
    # one mesh per geometry ID, store as kwargs for the object
    meshes = {}
    for gid in v_seq.keys():
        v, f = util.append_faces(v_seq[gid], f_seq[gid])
        name = id_name[gid]
        meshes[name] = {
            "vertices": v,
            "faces": f,
            "metadata": metadata.copy(),
        }
        # apply any keyword arguments that aren't None
        meshes[name].update({k: v for k, v in kwargs.items() if v is not None})

    # turn the item / component representation into
    # a MultiDiGraph to compound our pain
    g = nx.MultiDiGraph()
    # build items are the only things that exist according to 3MF
    # so we accomplish that by linking them to the base frame
    # if partnumbers are None, the key will be an int
    counts = {}
    for gid, tf, partnumber in build_items:
        # copies of an object can share a partnumber but edge keys are unique
        if partnumber is not None and g.has_edge("world", gid, key=partnumber):
            partnumber = unique_name(partnumber, g["world"][gid], counts)
        g.add_edge("world", gid, key=partnumber, matrix=tf)
    # components are instances which need to be linked to base
    # frame by a build_item
    for start, group in components.items():
        for gid, tf in group:
            g.add_edge(start, gid, matrix=tf)

    # turn the graph into kwargs for a scene graph
    # flatten the scene structure and simplify to
    # a single unique node per instance
    graph_args = []
    parents = defaultdict(set)
    used_names = set()
    for path in graph.multigraph_paths(G=g, source="world"):
        # collect all the transform on the path
        transforms = graph.multigraph_collect(G=g, traversal=path, attrib="matrix")
        # combine them into a single transform
        if len(transforms) == 1:
            transform = transforms[0]
        else:
            transform = util.multi_dot(transforms)

        # the last element of the path should be the geometry
        last = path[-1][0]
        # if someone included an undefined component, skip it
        if last not in id_name:
            log.warning(f"id {last} included but not defined!")
            continue

        if len(path[-1]) > 1 and isinstance(path[-1][1], str):
            # use the `partnumber` as the name
            name = path[-1][1]
        else:
            # use the name from the id
            name = id_name[last]

        # make the name unique
        name = unique_name(name, used_names)
        used_names.add(name)

        # index in meshes
        geom = id_name[last]

        # collect parents if we want to combine later
        if len(path) > 2:
            parent = path[-2][0]
            parents[parent].add(last)

        graph_args.append(
            {
                "frame_from": "world",
                "frame_to": name,
                "matrix": transform,
                "geometry": geom,
            }
        )

    # solidworks will export each body as its own mesh with the part
    # name as the parent so optionally rename and combine these bodies
    if postprocess and all("body" in i.lower() for i in meshes.keys()):
        # don't rename by default
        rename = {k: k for k in meshes.keys()}
        for parent, mesh_name in parents.items():
            # only handle the case where a parent has a single child
            # if there are multiple children we would do a combine op
            if len(mesh_name) != 1:
                continue
            # rename the part
            rename[id_name[next(iter(mesh_name))]] = id_name[parent].split("(")[0]

        reserved = set(rename.values())
        renamed, counts = {}, {}
        for k, m in meshes.items():
            name = rename[k]
            if name != k and (name in renamed or rename.get(name) == name):
                rename[k] = unique_name(name, reserved, counts)
                reserved.add(rename[k])
            renamed[rename[k]] = m
        meshes = renamed
        # rename geometry references in the scene graph
        for arg in graph_args:
            if "geometry" in arg:
                arg["geometry"] = rename[arg["geometry"]]

    # construct the kwargs to load the scene
    kwargs = {
        "base_frame": "world",
        "graph": graph_args,
        "geometry": meshes,
        "metadata": metadata,
    }

    return kwargs


def export_3MF(mesh, batch_size=4096, compression=zipfile.ZIP_DEFLATED, compresslevel=5):
    """
    Converts a Trimesh object into a 3MF file.

    Parameters
    ---------
    mesh trimesh.trimesh
      Mesh or Scene to export.
    batch_size : int
      Number of nodes to write per batch.
    compression : zipfile.ZIP_*
      Type of zip compression to use in this export.
    compresslevel : int
      Specify the 0-9 compression level.

    Returns
    ---------
    export : bytes
      Represents geometry as a 3MF file.
    """

    from ..scene.scene import Scene

    if not isinstance(mesh, Scene):
        mesh = Scene(mesh, metadata=getattr(mesh, "metadata", None))

    # the specification default which is used if units aren't defined
    unit = "millimeter"
    if mesh.units is not None:
        try:
            scale = to_inch(mesh.units)
            # get the 3MF name for our units, i.e. "inches" -> "inch"
            names = [u for u in _UNITS if np.isclose(to_inch(u), scale, atol=0.0)]
            if len(names) > 0:
                unit = names[0]
            else:
                # 3MF can't represent these units so convert the geometry
                mesh = mesh.convert_units(unit)
        except ValueError:
            log.warning(f"unknown units `{mesh.units}` exported as `{unit}`")

    geometry = mesh.geometry
    graph = mesh.graph.to_networkx()
    base_frame = mesh.graph.base_frame

    # only export nodes with geometry on or below them as cameras,
    # lights and empty frames have no object for an item to reference
    has_geometry = set(mesh.graph.nodes_geometry)
    # children come before parents in a postorder traversal
    nodes = []
    for node in nx.dfs_postorder_nodes(graph, base_frame):
        if node in has_geometry or any(n in has_geometry for n in graph[node]):
            has_geometry.add(node)
            nodes.append(node)
    graph = graph.subgraph(nodes)

    # xml namespaces
    model_nsmap = {
        None: "http://schemas.microsoft.com/3dmanufacturing/core/2015/02",
        "m": "http://schemas.microsoft.com/3dmanufacturing/material/2015/02",
        "p": "http://schemas.microsoft.com/3dmanufacturing/production/2015/06",
        "b": "http://schemas.microsoft.com/3dmanufacturing/beamlattice/2017/02",
        "s": "http://schemas.microsoft.com/3dmanufacturing/slice/2015/07",
        "sc": "http://schemas.microsoft.com/3dmanufacturing/securecontent/2019/04",
    }

    rels_nsmap = {None: "http://schemas.openxmlformats.org/package/2006/relationships"}

    # {geometry name or ("node", node): sequential 3MF object id}
    model_ids = defaultdict(lambda: str(len(model_ids) + 1))

    def object_id(node, data):
        # nodes with children are written as a `components` object
        # which also references the node's own geometry
        if len(graph[node]) > 0:
            return model_ids[("node", node)]
        return model_ids[data.get("geometry", node)]

    # 3mf archive dict {path: BytesIO}
    file_obj = io.BytesIO()

    # specify the parameters for the zip container
    zip_kwargs = {"compression": compression, "compresslevel": compresslevel}

    with zipfile.ZipFile(file_obj, mode="w", **zip_kwargs) as z:
        # 3dmodel.model
        with (
            z.open("3D/3dmodel.model", mode="w") as f,
            etree.xmlfile(f, encoding="utf-8") as xf,
        ):
            xf.write_declaration()

            # stream elements
            with xf.element("model", {"unit": unit}, nsmap=model_nsmap):
                # write valid 3MF core metadata from scene.metadata
                for key, value in (mesh.metadata or {}).items():
                    if key in _METADATA_NAMES and isinstance(value, str):
                        with xf.element("metadata", {"name": key}):
                            xf.write(value)

                # objects with mesh data and/or references to other objects
                with xf.element("resources"):
                    # stream objects with actual mesh data
                    for i, (name, m) in enumerate(geometry.items()):
                        # attributes for object
                        attribs = {
                            "id": model_ids[name],
                            "name": name,
                            "type": "model",
                            "p:UUID": str(uuid.uuid4()),
                        }
                        with xf.element("object", **attribs):
                            with xf.element("mesh"):
                                with xf.element("vertices"):
                                    # vertex nodes are written directly to the file
                                    # so make sure lxml's buffer is flushed
                                    xf.flush()
                                    for i in range(0, len(m.vertices), batch_size):
                                        batch = m.vertices[i : i + batch_size]
                                        fragment = (
                                            '<vertex x="{}" y="{}" z="{}" />' * len(batch)
                                        )
                                        f.write(
                                            fragment.format(*batch.flatten()).encode(
                                                "utf-8"
                                            )
                                        )
                                with xf.element("triangles"):
                                    xf.flush()
                                    for i in range(0, len(m.faces), batch_size):
                                        batch = m.faces[i : i + batch_size]
                                        fragment = (
                                            '<triangle v1="{}" v2="{}" v3="{}" />'
                                            * len(batch)
                                        )
                                        f.write(
                                            fragment.format(*batch.flatten()).encode(
                                                "utf-8"
                                            )
                                        )

                    # stream components, children first as an object
                    # has to be defined before it can be referenced
                    for node in nodes:
                        if node == base_frame:
                            continue
                        if len(graph[node]) == 0:
                            continue

                        attribs = {
                            "id": model_ids[("node", node)],
                            "name": node,
                            "type": "model",
                            "p:UUID": str(uuid.uuid4()),
                        }
                        with xf.element("object", **attribs):
                            with xf.element("components"):
                                geom = mesh.graph.transforms.node_data[node].get(
                                    "geometry"
                                )
                                if geom is not None:
                                    xf.write(
                                        etree.Element(
                                            "component", {"objectid": model_ids[geom]}
                                        )
                                    )
                                for next, data in graph[node].items():
                                    transform = " ".join(
                                        str(i)
                                        for i in np.array(data["matrix"])[
                                            :3, :4
                                        ].T.flatten()
                                    )
                                    xf.write(
                                        etree.Element(
                                            "component",
                                            {
                                                "objectid": object_id(next, data),
                                                "transform": transform,
                                            },
                                        )
                                    )

                # stream build (objects on base_frame)
                with xf.element("build", {"p:UUID": str(uuid.uuid4())}):
                    for node, data in graph[base_frame].items():
                        transform = " ".join(
                            str(i) for i in np.array(data["matrix"])[:3, :4].T.flatten()
                        )
                        uuid_tag = "{{{}}}UUID".format(model_nsmap["p"])
                        xf.write(
                            etree.Element(
                                "item",
                                {
                                    "objectid": object_id(node, data),
                                    "transform": transform,
                                    uuid_tag: str(uuid.uuid4()),
                                    "partnumber": node,
                                },
                                nsmap=model_nsmap,
                            )
                        )

        # .rels
        with z.open("_rels/.rels", "w") as f, etree.xmlfile(f, encoding="utf-8") as xf:
            xf.write_declaration()
            # stream elements
            with xf.element("Relationships", nsmap=rels_nsmap):
                xf.write(
                    etree.Element(
                        "Relationship",
                        Type=_MODEL_RELATIONSHIP,
                        Target="/3D/3dmodel.model",
                        Id="rel0",
                    )
                )

        # [Content_Types].xml
        with (
            z.open("[Content_Types].xml", "w") as f,
            etree.xmlfile(f, encoding="utf-8") as xf,
        ):
            xf.write_declaration()
            # xml namespaces
            nsmap = {None: "http://schemas.openxmlformats.org/package/2006/content-types"}

            # stream elements
            types = [
                ("jpeg", "image/jpeg"),
                ("jpg", "image/jpeg"),
                ("model", "application/vnd.ms-package.3dmanufacturing-3dmodel+xml"),
                ("png", "image/png"),
                ("rels", "application/vnd.openxmlformats-package.relationships+xml"),
                (
                    "texture",
                    "application/vnd.ms-package.3dmanufacturing-3dmodeltexture",
                ),
            ]
            with xf.element("Types", nsmap=nsmap):
                for ext, ctype in types:
                    xf.write(etree.Element("Default", Extension=ext, ContentType=ctype))

    return file_obj.getvalue()


def _attrib_to_transform(attrib):
    """
    Extract a homogeneous transform from a dictionary.

    Parameters
    ------------
    attrib: dict, optionally containing 'transform'

    Returns
    ------------
    transform: (4, 4) float, homogeonous transformation
    """

    transform = np.eye(4, dtype=np.float64)
    if "transform" in attrib:
        # wangle their transform format
        values = np.array(attrib["transform"].split(), dtype=np.float64).reshape((4, 3)).T
        transform[:3, :4] = values
    return transform


# do import here to keep lxml a soft dependency
try:
    import networkx as nx
    from lxml import etree

    from .common import XML_PARSER_OPTIONS

    _three_loaders = {"3mf": load_3MF}
    _3mf_exporters = {"3mf": export_3MF}
except BaseException as E:
    from ..exceptions import ExceptionWrapper

    _three_loaders = {"3mf": ExceptionWrapper(E)}
    _3mf_exporters = {"3mf": ExceptionWrapper(E)}
