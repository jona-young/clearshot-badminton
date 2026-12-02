import Image from "next/image";
import Link from "next/link";

import { footerLinks, nav, site } from "@/content/site";

export function SiteFooter() {
  return (
    <footer className="border-t-[3px] border-foreground">
      <div className="page-wrap flex flex-col gap-6 py-10 text-[15px] text-muted-foreground md:flex-row md:justify-between">
        <div>
          <Image
            src="/brand/svg/clearshot-logo-horizontal-color.svg"
            alt={site.name}
            width={635}
            height={168}
            className="-ml-1.5 h-11 w-auto"
          />
          <p className="mt-2">{site.tagline}</p>
          <p className="mt-1">{site.basedIn}</p>
        </div>
        <nav className="flex flex-wrap content-start gap-x-6 gap-y-2">
          {[...nav, ...footerLinks].map((item) => (
            <Link key={item.href} href={item.href} className="text-foreground hover:opacity-85">
              {item.label}
            </Link>
          ))}
        </nav>
      </div>
    </footer>
  );
}
