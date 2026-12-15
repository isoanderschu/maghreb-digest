/** @type {import('next').NextConfig} */

// What the pages load: scripts, styles, logos and avatars from this origin;
// story pictures through /img, or straight from the publisher (https) when
// the proxy fails; the feedback form's screenshot previews as data: URLs.
// Next.js inlines its hydration data as <script> tags and the components set
// style attributes, hence 'unsafe-inline' for scripts and styles. `next dev`
// also needs eval for hot reloading; production builds do not.
const dev = process.env.NODE_ENV === "development";
const csp = [
  "default-src 'self'",
  `script-src 'self' 'unsafe-inline'${dev ? " 'unsafe-eval'" : ""}`,
  "style-src 'self' 'unsafe-inline'",
  "img-src 'self' https: data: blob:",
  "connect-src 'self'",
  "object-src 'none'",
  "base-uri 'self'",
  "form-action 'self'",
  "frame-ancestors 'none'",
].join("; ");

const nextConfig = {
  poweredByHeader: false,
  async headers() {
    return [
      {
        source: "/:path*",
        headers: [
          // Personal, single-reader tool that summarises other outlets'
          // reporting. Unlisted rather than private, so keep it out of search
          // indexes.
          { key: "X-Robots-Tag", value: "noindex, nofollow" },
          { key: "Content-Security-Policy", value: csp },
          { key: "X-Content-Type-Options", value: "nosniff" },
          { key: "X-Frame-Options", value: "DENY" },
          // Publishers should not learn from the Referer which page sent the
          // reader. Not "no-referrer": under it, browsers send "Origin: null"
          // on the feedback POST and api/feedback would refuse it.
          { key: "Referrer-Policy", value: "same-origin" },
          { key: "Permissions-Policy", value: "camera=(), microphone=(), geolocation=()" },
        ],
      },
    ];
  },
};
export default nextConfig;
