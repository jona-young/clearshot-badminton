import Image from "next/image";
import Link from "next/link";

import { buttonVariants } from "@/components/ui/button";
import { nav, site } from "@/content/site";

import { MobileMenu } from "./MobileMenu";

export function SiteHeader() {
  return (
    <header className="sticky top-0 z-40 border-b bg-background/80 backdrop-blur">
      <div className="mx-auto flex h-16 max-w-6xl items-center justify-between px-4">
        <Link href="/" className="-ml-1 block">
          <Image
            src="/brand/svg/clearshot-logo-horizontal-color.svg"
            alt={`${site.name} home`}
            width={635}
            height={168}
            priority
            className="h-10 w-auto"
          />
        </Link>

        <nav className="hidden items-center gap-1 md:flex">
          {nav.map((item) => (
            <Link key={item.href} href={item.href} className={buttonVariants({ variant: "ghost" })}>
              {item.label}
            </Link>
          ))}
          <Link href="/replay" className={buttonVariants({ className: "ml-2" })}>
            Try the demo
          </Link>
        </nav>

        <MobileMenu />
      </div>
    </header>
  );
}
