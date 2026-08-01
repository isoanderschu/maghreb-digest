/** @type {import('next').NextConfig} */
const nextConfig = {
  // Personal, single-reader tool that summarises other outlets' reporting.
  // Unlisted rather than private, so keep it out of search indexes.
  async headers() {
    return [
      {
        source: "/:path*",
        headers: [{ key: "X-Robots-Tag", value: "noindex, nofollow" }],
      },
    ];
  },
};
export default nextConfig;
