import http.server
import socketserver
import mimetypes

PORT = 8000

# Explicitly initialize and override common extension overrides
mimetypes.init()
mimetypes.add_type('text/javascript', '.js')
mimetypes.add_type('text/plain', '.wgsl')

class RelativisticWGSLExtensionHandler(http.server.SimpleHTTPRequestHandler):
    def end_headers(self):
        # Prevent caching during active development
        self.send_header("Cache-Control", "no-cache, no-store, must-revalidate")
        self.send_header("Pragma", "no-cache")
        self.send_header("Expires", "0")
        super().end_headers()

# Force the mapping directly into the handler instance dictionary
RelativisticWGSLExtensionHandler.extensions_map.update({
    '.js': 'text/javascript',
    '.wgsl': 'text/plain',
})

print(f"Kerr Black Hole Engine running at: http://localhost:{PORT}")
with socketserver.TCPServer(("", PORT), RelativisticWGSLExtensionHandler) as httpd:
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping Server.")