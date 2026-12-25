# Yol kapanması verisi: 6 Şubat 2023 depremleri

`prepare_roads.py` ile üretilir. Her dosya bir kenttir; koordinatlar UTM 37N (EPSG:32637), metre.

| Dosya | Kent | Kaynak paket |
|---|---|---|
| `AOI04.json.gz` | Kahramanmaraş | EMSR648 AOI04, GRA_MONIT01 |
| `AOI05.json.gz` | Malatya | EMSR648 AOI05, GRA_PRODUCT |
| `AOI18.json.gz` | Kırıkhan | EMSR648 AOI18, GRA_PRODUCT |
| `AOI12.json.gz` | Erdemoğlu | EMSR648 AOI12, GRA_MONIT01 |
| `AOI20.json.gz` | Elbistan | EMSR648 AOI20, GRA_MONIT01 |

- `segments`: kavşaklar arası yol parçaları; `xy` çizgi, `w` yol genişliği (m, EMS yol sınıfından), `blocked` uzman "Blocked road / interruption" işareti.
- `buildings`: hasarlı (`cls` 2) ve yıkık (`cls` 3) binaların ayak izleri.

Kaynaklar: hasar dereceleri, yol ağı ve kapanma işaretleri © European Union, Copernicus Emergency Management Service (EMSR648); bina ayak izleri © OpenStreetMap katkıcıları, ODbL (20 Mart 2023 durumu).

Kısıtlar: kapanma işaretleri eksik olabilir. Hasar ve kapanmaları aynı uzmanlar aynı görüntülerden işaretlemiştir. Ayak izlerinin bir bölümü depremden sonra çizilmiştir.
