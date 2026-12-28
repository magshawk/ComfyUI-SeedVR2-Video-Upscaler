# SeedVR2 Deler

## Installasjon

Se [README](README.md#install) for installasjon med Git. Start ComfyUI på nytt og åpne SeedVR2_Deler.json.

## Bruk

Velg video i Load Video. Kontroller at modell og VAE stemmer med filene dine. Behold de tre direkte koblingene. Trykk Run én gang. Denne noden tar seg av oppskalering, lagring og sammenslåing. Sjekk terminalen for filsti og fremdrift. Resultatet lagres på serveren, uten forhåndsvisning i noden.

- Start med 9 bilder, 1,5× og tile_size 256. Prøv 5 bilder, 1,25× og eventuelt 128 ved minnefeil. Små fliser kan gi synlige skjøter. Øk til 13 eller 17 bilder hvis du har plass og ønsker mer sammenheng mellom bildene.
- test_one_part lager bare første del for lengre videoer. Slå av og kjør på nytt for hele videoen. En ferdig første del brukes om igjen.
- Hver del etter den første får med siste bilde fra forrige del som kontekst. Den ekstra kopien fjernes før lagring. Siste del fylles ut ved behov og kuttes tilbake til riktig lengde. Små forskjeller i detaljer eller lys kan likevel være synlige ved overgangene.
- Noden bruker SeedVR2-preprosessering, tiled VAE, SeedVR2-conditioning, Euler/simple, ett steg, CFG 1, fast seed og ingen fargekorreksjon. Den behandler én del om gangen. ComfyUI kan beholde modellvekter og reservert GPU-minne mellom delene.
- Bruk vanlige SDR-klipp med konstant bildefrekvens, kvadratiske piksler og synkron start på lyd og bilde. Variabel FPS kan gi synkfeil. Eventuell konvertering til CFR må gjøres først. Sluttfilen er MP4, H.264 CRF 15, 8-bit 4:2:0, med første lydspor konvertert til AAC 192 kbit/s hvis det finnes. Undertekster og ekstra spor utelates. Oddetallsdimensjoner får en ekstra piksel. Beregn plass til både delene og sluttfilen.

## Gjenoppta

Start ComfyUI igjen ved behov og trykk Run med samme kilde, filnavn, modeller og innstillinger. Kilden leses fra starten, men fullførte MP4-deler med forventet bildeantall hoppes over ved oppskalering. Uferdige filer med partial i navnet erstattes. For en skadet del kan du flytte den ut av mappen og kjøre på nytt. Endre job_name hvis du har byttet ut modellvekter under samme filnavn eller ønsker en ny, separat kjøring. Unngå to samtidige kjøringer i samme jobbmappe.

Delene finnes i ComfyUIs output/SeedVR2/<filnavn_id>/. Hver del er en selvstendig MP4 uten lyd. final.mp4 lages fra delene uten ny videokoding. Ved feil bare i sammenslåingen kan du kjøre samme jobb igjen. parts.txt kan også brukes med FFmpeg fra jobbmappen etter at alle deler er klare.

```bash
ffmpeg -n -f concat -safe 1 -i parts.txt -i "/sti/til/original.mp4" -map 0:v:0 -map '1:a:0?' -c:v copy -c:a aac -b:a 192k manuelt.mp4
```

## Teststatus

Oppdeling, avbrudd etter første del, gjenbruk, bildeantall, bildefrekvens og lyd er testet med syntetiske videoer og enkel skalering som erstatning for AI. ComfyUI-integrasjonen og GPU-minnebehovet er ikke testet på maskinvare. Ved feil, ta vare på traceback fra ComfyUI-terminalen.
