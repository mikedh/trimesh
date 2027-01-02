try:
    from . import generic as g
except BaseException:
    import generic as g


class ViewTest(g.unittest.TestCase):
    def test_JSHTML(self):
        import trimesh.viewer.notebook as js

        m = g.get_mesh("featuretype.STL")
        s = m.scene()

        # a viewable scene
        html = js.scene_to_html(s)
        assert len(html) > 0

        # check it out as an LXML document
        from html import unescape

        from lxml.html import fromstring

        h = fromstring(html)

        # everything should be inlined into a single script
        (script,) = h.iter("script")
        assert script.get("src") is None
        # the embedded GLB should be exactly the scene we exported
        embedded = script.text_content().split("base64,", 1)[1].split('"', 1)[0]
        assert g.base64.b64decode(embedded) == s.export(file_type="glb")

        # escaping for `srcdoc` should be exactly undone by the browser
        escaped = js.scene_to_html(s, escape_quotes=True)
        assert '"' not in escaped
        assert unescape(escaped) == html

        try:
            # make sure this is returning anything
            assert js.scene_to_notebook(s) is not None
        except ImportError:
            g.log.debug("Probably no IPython to test", exc_info=True)

    def test_inNB(self):
        import trimesh.viewer.notebook as js

        # should only return True inside
        # jypyter/IPython notebooks
        assert not js.in_notebook()


if __name__ == "__main__":
    g.trimesh.util.attach_to_log()
    g.unittest.main()
