import type { NextConfig } from "next";

// Static export: the page is plain HTML/JS that calls the FastAPI server from the browser,
// so it can be hosted as a Render static site. Set NEXT_PUBLIC_API_URL at build time.
const nextConfig: NextConfig = {
  output: "export",
  images: { unoptimized: true },
};

export default nextConfig;
