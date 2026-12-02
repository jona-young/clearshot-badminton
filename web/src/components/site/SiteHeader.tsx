import Image from "next/image";
import Link from "next/link";

import { buttonVariants } from "@/components/ui/button";
import { nav, site } from "@/content/site";

import { MobileMenu } from "./MobileMenu";

export function SiteHeader() {
  return (
    <header className="sticky top-0 z-40 bg-background/90 backdrop-blur">
      <div className="page-wrap flex items-center justify-between gap-4 py-4 md:py-6">
        <Link href="/" className="-my-2 -ml-1.5 block">
          <Image
            src="/brand/svg/clearshot-logo-horizontal-color.svg"
            alt={`${site.name} home`}
            width={635}
            height={168}
            priority
            className="h-11 w-auto md:h-[52px]"
          />
        </Link>

        <nav className="hidden items-center gap-7 md:flex">
          {nav.map((item) => (
            <Link key={item.href} href={item.href} className="text-[15px] hover:opacity-85">
              {item.label}
            </Link>
          ))}
          <Link href="/replay" className={buttonVariants({ size: "lg" })}>
            Try the demo
          </Link>
        </nav>

        <MobileMenu />
      </div>
    </header>
  );
}
