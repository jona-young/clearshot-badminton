import Image from "next/image";
import Link from "next/link";

import { footerLinks, nav, site } from "@/content/site";

export function SiteFooter() {
  return (
    <footer className="border-t-2 border-foreground">
      <div className="mx-auto flex max-w-6xl flex-col gap-6 px-4 py-10 text-sm text-muted-foreground md:flex-row md:justify-between">
        <div>
          <Image
            src="/brand/svg/clearshot-logo-horizontal-color.svg"
            alt={site.name}
            width={635}
            height={168}
            className="-ml-1 h-9 w-auto"
          />
          <p className="mt-2">{site.tagline}</p>
          <p className="mt-1">{site.basedIn}</p>
        </div>
        <nav className="flex flex-wrap gap-x-6 gap-y-2">
          {[...nav, ...footerLinks].map((item) => (
            <Link key={item.href} href={item.href} className="hover:text-foreground">
              {item.label}
            </Link>
          ))}
        </nav>
      </div>
    </footer>
  );
}
